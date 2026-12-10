"""
API for the website.

Usage (from the project root):
    python -m uvicorn backend.main:app --port 8000
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.service import Service

service = Service()


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start()
    yield


app = FastAPI(title="NIFTY 50 prediction API", lifespan=lifespan)


def require_data():
    if service.table is None:
        raise HTTPException(503, service.error or "Prices are still downloading. Try again in a minute.")


@app.get("/api/status")
def status():
    return service.status()


@app.get("/api/stocks")
def stocks():
    require_data()
    return service.overview()


@app.get("/api/stocks/{symbol}")
def stock(symbol: str):
    require_data()
    found = service.stock(symbol)
    if found is None:
        raise HTTPException(404, f"{symbol} is not a NIFTY 50 stock")
    return found


@app.get("/api/decisions")
def decisions():
    require_data()
    return service.decisions()


@app.get("/api/news")
def news():
    return {**service.news.status(), "items": service.news.latest()}


@app.get("/api/model")
def model():
    return service.model_report()


# ---------- paper-trading simulator ----------
class NewAccount(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    mode: Literal["live", "replay"]
    capital: float = Field(ge=10_000, le=1_000_000_000)
    start: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")   # replay only


@app.get("/api/simulator")
def accounts():
    return {**service.status(), "accounts": service.accounts.list()}


@app.post("/api/simulator", status_code=201)
def create_account(new: NewAccount):
    require_data()
    try:
        return {"id": service.accounts.create(new.name.strip() or "Account", new.mode, new.capital,
                                              service.sessions, service.nifty, new.start)}
    except ValueError as e:
        raise HTTPException(422, str(e))


class NewPair(BaseModel):
    capital: float = Field(ge=10_000, le=1_000_000_000)


@app.post("/api/simulator/pair", status_code=201)
def create_pair(new: NewPair):
    """Two live runs, with and without news, that start together."""
    require_data()
    return {"ids": service.accounts.create_pair(new.capital, service.sessions, service.sessions_with_news(), service.nifty)}


@app.get("/api/simulator/{account}")
def account(account: int):
    found = service.accounts.get(account)
    if found is None:
        raise HTTPException(404, "This simulation does not exist")
    return {**found, "status": service.status()}


@app.delete("/api/simulator/{account}", status_code=204)
def delete_account(account: int):
    if not service.accounts.delete(account):
        raise HTTPException(404, "This simulation does not exist")
