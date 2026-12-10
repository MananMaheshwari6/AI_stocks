"""
API for the website.

Usage (from the project root):
    python -m uvicorn backend.main:app --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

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


@app.get("/api/model")
def model():
    return service.model_report()
