"""
Fine-tune several starting models on Indian headlines and keep the best.

The choice uses validation headlines only. adapt.py then improves the winner on
real news headlines. Finished candidates are skipped on a rerun.

Usage:
    .venv/Scripts/python -m news_model.train_sentiment
"""

import gc
import json

import torch

from news_model import config
from news_model.sentiment import fine_tune
from news_model.sentiment_data import load

CANDIDATES = {
    "finbert": dict(base="ProsusAI/finbert"),
    "finbert, headline only": dict(base="ProsusAI/finbert", per_company=False),
    "roberta": dict(base="FacebookAI/roberta-base"),
    "deberta-v3": dict(base="microsoft/deberta-v3-base", batch=16),
}


def main():
    data = load()
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    print(data.groupby("split").size().to_dict(), "of which NIFTY 50:", data[data["nifty50"]].groupby("split").size().to_dict())
    log = config.OUT / "training.json"
    results = json.loads(log.read_text())["candidates"] if log.exists() else {}
    for name, options in CANDIDATES.items():
        if name in results:
            continue                        # finished in an earlier run; delete training.json to start over
        print(name)
        best = max((max(r["validation_f1"]) for r in results.values()), default=-1.0)
        model, history = fine_tune(train=train, val=val, **options)
        results[name] = {**options, "validation_f1": history}
        if max(history) > best:
            model.save(config.BASE_DIR)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        winner = max(results, key=lambda n: max(results[n]["validation_f1"]))
        config.OUT.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps({"chosen": {"name": winner, **CANDIDATES[winner]}, "candidates": results}, indent=2) + "\n")
    print(log.read_text())


if __name__ == "__main__":
    main()
