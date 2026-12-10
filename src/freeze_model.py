"""
Freeze the current market model as a versioned, read-only release.

Copies the model and its test predictions to models/market_<version>/ and
writes manifest.json (file hashes, features, split, scores). The simulator and
the fusion model should load from there, so retraining in src/ cannot silently
change their results. Refuses to overwrite an existing version.

Usage:
    python src/freeze_model.py v1
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from xgboost import XGBClassifier

import labeling
import train_model

ROOT = Path(__file__).resolve().parents[1]
FILES = {"market_model_xgb.json": "model.json",
         "market_model_test_predictions.csv": "test_predictions.csv"}


def sha256(path: Path) -> str:
    # Ignore CRLF/LF differences: git may rewrite line endings on checkout
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(version: str):
    out = ROOT / "models" / f"market_{version}"
    if out.exists():
        sys.exit(f"{out} already exists. Frozen versions are never overwritten; use a new version.")
    out.mkdir(parents=True)
    for source, target in FILES.items():
        shutil.copyfile(ROOT / "src" / source, out / target)

    model = XGBClassifier()
    model.load_model(out / "model.json")
    p = pd.read_csv(out / "test_predictions.csv")
    manifest = {
        "version": version,
        "features": model.get_booster().feature_names,
        "classes": {"0": "SELL", "1": "HOLD", "2": "BUY"},
        "label": {"profit_target": labeling.PROFIT_TARGET, "stop_loss": labeling.STOP_LOSS,
                  "horizon_days": labeling.MAX_HORIZON},
        "split": {"train_end": train_model.TRAIN_END,
                  "validation": [train_model.VAL_START, train_model.VAL_END],
                  "test_start": train_model.TEST_START},
        "test_scores": {
            "rows": len(p),
            "accuracy": round(accuracy_score(p["label"], p["pred"]), 4),
            "macro_f1": round(f1_score(p["label"], p["pred"], average="macro"), 4),
            "mcc": round(matthews_corrcoef(p["label"], p["pred"]), 4),
        },
        "sha256": {name: sha256(out / name) for name in FILES.values()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen: {out}")
    print(json.dumps(manifest["test_scores"]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/freeze_model.py <version>   e.g. v1")
    main(sys.argv[1])
