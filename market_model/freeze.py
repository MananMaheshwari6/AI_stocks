"""
Freeze the current market model as a versioned, read-only release.

Copies models/work_<version>/ to models/market_<version>/ and
writes manifest.json (file hashes, features, split, scores). The simulator and
the fusion model should load from there, so retraining cannot silently
change their results. Refuses to overwrite an existing version.

Usage:
    python -m market_model.freeze v1
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from xgboost import XGBClassifier

from market_model import config

FILES = ["model.json", "test_predictions.csv"]


def sha256(path: Path) -> str:
    # Ignore CRLF/LF differences: git may rewrite line endings on checkout
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(version: str):
    work = config.MODELS / f"work_{version}"
    out = config.MODELS / f"market_{version}"
    if out.exists():
        sys.exit(f"{out} already exists. Frozen versions are never overwritten; use a new version.")
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(work / name, out / name)

    model = XGBClassifier()
    model.load_model(out / "model.json")
    p = pd.read_csv(out / "test_predictions.csv")
    manifest = {
        "version": version,
        "features": model.get_booster().feature_names,
        "classes": {"0": "SELL", "1": "HOLD", "2": "BUY"},
        "label": {"profit_target": config.PROFIT_TARGET, "stop_loss": config.STOP_LOSS,
                  "horizon_days": config.MAX_HORIZON},
        "split": {"train_end": config.TRAIN_END,
                  "validation": [config.VAL_START, config.VAL_END],
                  "test_start": config.TEST_START},
        "test_scores": {
            "rows": len(p),
            "accuracy": round(accuracy_score(p["label"], p["pred"]), 4),
            "macro_f1": round(f1_score(p["label"], p["pred"], average="macro"), 4),
            "mcc": round(matthews_corrcoef(p["label"], p["pred"]), 4),
        },
        "sha256": {name: sha256(out / name) for name in FILES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen: {out}")
    print(json.dumps(manifest["test_scores"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m market_model.freeze <version>   e.g. v1")
    main(sys.argv[1])
