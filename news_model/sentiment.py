"""Loading, training and running the sentiment models."""

import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from news_model import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_TOKENS = 96
PROGRESS_FILE = config.MODEL_DIR / "work" / "progress.txt"
if DEVICE == "cuda":
    # Past the card's own memory Windows silently spills into normal RAM, which is many times slower.
    # With a limit, PyTorch frees its unused memory instead.
    torch.cuda.set_per_process_memory_fraction(0.85)


class SentimentModel:
    """
    Predicts negative / neutral / positive for a headline.

    With `per_company`, the company name is given as a second input, so the
    answer is about that company. Off-the-shelf FinBERT cannot do this.
    """

    def __init__(self, name_or_path: str, per_company: bool = True):
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path).to(DEVICE).eval()
        self.per_company = per_company
        names = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.order = [names[label] for label in config.LABELS]      # models order their outputs differently

    def encode(self, headlines, entities):
        second = (list(entities),) if self.per_company else ()
        return self.tokenizer(list(headlines), *second, padding=True, truncation=True,
                              max_length=MAX_TOKENS, return_tensors="pt").to(DEVICE)

    @torch.inference_mode()
    def predict_proba(self, headlines, entities, batch: int = 32) -> np.ndarray:
        """Columns: negative, neutral, positive."""
        headlines, entities = list(headlines), list(entities)
        self.model.eval()
        out = []
        for i in range(0, len(headlines), batch):
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = self.model(**self.encode(headlines[i:i + batch], entities[i:i + batch])).logits
            out.append(logits.float().softmax(-1).cpu().numpy()[:, self.order])
        return np.concatenate(out)

    @torch.inference_mode()
    def embed(self, headlines, entities, batch: int = 32) -> np.ndarray:
        """The model's internal summary of each headline: the average of its last layer over the words."""
        headlines, entities = list(headlines), list(entities)
        out = []
        for i in range(0, len(headlines), batch):
            inputs = self.encode(headlines[i:i + batch], entities[i:i + batch])
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                hidden = self.model.base_model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            out.append(((hidden.float() * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return np.concatenate(out)

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def fine_tune(base: str, train, val, epochs: int = 4, lr: float = 2e-5, batch: int = 32, seed: int = 42,
              per_company: bool = True, freeze_words: bool = False,
              title: str = "") -> tuple[SentimentModel, list[float]]:
    """
    Train on `train`, keep the epoch with the best macro-F1 on `val`.

    `train` has headline, entity and either y (the label) or the three columns
    in config.LABELS (how likely each label is).
    `freeze_words` keeps the word vectors fixed: DeBERTa's are half of the model
    and training them does not fit in 4 GB.
    """
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = SentimentModel.__new__(SentimentModel)
    m.per_company, m.order = per_company, [0, 1, 2]
    m.tokenizer = AutoTokenizer.from_pretrained(base)
    m.model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=3, id2label=dict(enumerate(config.LABELS)),
        label2id={label: i for i, label in enumerate(config.LABELS)}, ignore_mismatched_sizes=True).float()
    # FinBERT's own output layer has another label order, so always start with a fresh one
    for layer in m.model.classifier.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    m.model.to(DEVICE)

    headlines, entities = train["headline"].to_numpy(), train["entity"].to_numpy()
    soft = set(config.LABELS) <= set(train.columns)
    targets = torch.tensor(train[config.LABELS].to_numpy("float32") if soft else train["y"].to_numpy())
    steps = epochs * int(np.ceil(len(train) / batch))
    if freeze_words:
        m.model.get_input_embeddings().requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in m.model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01,
                                  fused=DEVICE == "cuda")
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best, best_state, history = -1.0, None, []
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    step, started = 0, time.time()
    for epoch in range(epochs):
        m.model.train()
        order = rng.permutation(len(train))
        for i in range(0, len(order), batch):
            rows = order[i:i + batch]
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = m.model(**m.encode(headlines[rows], entities[rows])).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), targets[rows].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if step % 50 == 0:
                left = (time.time() - started) / step * (steps - step) / 60
                line = f"{title or base}: {step / steps:.0%} done, about {left:.0f} min left"
                PROGRESS_FILE.write_text(line + "\n")
                if step % 500 == 0:
                    print(" ", line, flush=True)
        f1 = f1_score(val["y"], m.predict_proba(val["headline"], val["entity"]).argmax(1), average="macro")
        history.append(round(float(f1), 4))
        print(f"  {base} epoch {epoch + 1}: validation macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
    m.model.load_state_dict(best_state)
    return m, history
