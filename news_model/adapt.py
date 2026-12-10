"""
Teach the model what real news headlines look like.

SEntFiN has almost no lists such as "Stocks to watch: Infosys, SBI, ITC", but
they are about a quarter of real headlines, and the model trained on SEntFiN
alone calls them good news. Two ways to fix that, both using 2020-2022 news:

- lists: such a list with no direction in it is neutral for every company named
- lists + news: also learn from ordinary headlines, where the label is the
  average opinion of the SEntFiN model and of FinBERT (no human labels needed)

The version kept is the one whose score agrees best with same-day prices in
2023, as long as it loses no more than 0.02 macro-F1 on SEntFiN validation.

Usage:
    .venv/Scripts/python -m news_model.adapt
"""

import gc
import json

import numpy as np
import pandas as pd
import torch

from news_model import config, prices
from news_model.evaluate_sentiment import rank_correlation
from news_model.lists import is_plain_list
from news_model.sentiment import SentimentModel, fine_tune
from news_model.sentiment_data import load

LISTS, NEWS, SEED = 2000, 8000, 42
MAX_F1_LOSS = 0.02


def same_day_agreement(model: SentimentModel, news: pd.DataFrame) -> float:
    p = model.predict_proba(news["headline"], news["name"])
    table = prices.per_stock_session(news.assign(score=p[:, 2] - p[:, 0]), ["score"]).dropna(subset=["same_day"])
    return rank_correlation(table["score"], table["same_day"])


def main():
    data = load()
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    news = pd.read_parquet(config.HEADLINES_FILE).rename(columns={"name": "entity"})
    past = news[news["date"] <= config.TRAIN_END].drop_duplicates(["headline", "entity"])
    # Never teach a headline that is in SEntFiN's validation or test part
    past = past[~past["headline"].isin(data.loc[data["split"] != "train", "headline"])]
    plain = past["headline"].map(is_plain_list)
    year_2023 = prices.attach(news[news["date"].between(config.VAL_START, config.VAL_END)].rename(columns={"entity": "name"}))

    base, finbert = SentimentModel(config.BASE_DIR), SentimentModel("ProsusAI/finbert", per_company=False)
    labelled = train[["headline", "entity"]].join(pd.DataFrame(np.eye(3)[train["y"]], columns=config.LABELS, index=train.index))
    lists = past[plain].sample(LISTS, random_state=SEED)[["headline", "entity"]].assign(negative=0.0, neutral=1.0, positive=0.0)
    other = past[~plain].sample(NEWS, random_state=SEED)[["headline", "entity"]].copy()
    other[config.LABELS] = (base.predict_proba(other["headline"], other["entity"])
                            + finbert.predict_proba(other["headline"], other["entity"])) / 2
    print(f"{int(plain.sum())} of {len(past)} headlines from 2020-2022 are plain lists")

    from sklearn.metrics import f1_score
    def check(model):
        f1 = f1_score(val["y"], model.predict_proba(val["headline"], val["entity"]).argmax(1), average="macro")
        return {"sentfin_validation_f1": round(float(f1), 4), "agreement_with_2023_prices": round(same_day_agreement(model, year_2023), 4)}

    results = {"sentfin only": check(base), "finbert (for comparison)": check(finbert)}
    print(results, flush=True)
    floor = results["sentfin only"]["sentfin_validation_f1"] - MAX_F1_LOSS
    best, chosen = results["sentfin only"]["agreement_with_2023_prices"], "sentfin only"
    base.save(config.MODEL_DIR)
    del base, finbert
    options = json.loads((config.OUT / "training.json").read_text())["chosen"]
    options.pop("name")
    for name, parts in {"lists": [labelled, lists], "lists + news": [labelled, lists, other]}.items():
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = fine_tune(train=pd.concat(parts, ignore_index=True), val=val, freeze_words=True, title=f"version '{name}'", **options)
        results[name] = check(model)
        print(name, results[name], flush=True)
        if results[name]["sentfin_validation_f1"] >= floor and results[name]["agreement_with_2023_prices"] > best:
            best, chosen = results[name]["agreement_with_2023_prices"], name
            model.save(config.MODEL_DIR)
        del model
    (config.OUT / "adapting.json").write_text(json.dumps({"chosen": chosen, "versions": results}, indent=2) + "\n")
    print("Chosen:", chosen)


if __name__ == "__main__":
    main()
