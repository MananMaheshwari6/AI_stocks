"""
Record the final news model: file fingerprints and its headline results.

Usage:
    python -m news_model.freeze
"""

import hashlib
import json

from news_model import config


def main():
    def read(name):
        return json.loads((config.OUT / name).read_text())

    chosen, adapted, labels = read("training.json")["chosen"], read("adapting.json")["chosen"], read("sentiment.json")["labels"]
    manifest = {
        "model": "news_v1",
        "start_model": chosen["base"],
        "trained_on": f"SEntFiN training part + 2020-2022 news headlines (version '{adapted}')",
        "input": "headline and company name",
        "output": config.LABELS,
        "macro_f1": {k: {m: v[m]["macro_f1"] for m in ("ours", "finbert", "finbert_india")} for k, v in labels.items()},
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in sorted(config.MODEL_DIR.iterdir()) if f.is_file() and f.name != "manifest.json"},
    }
    (config.MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
