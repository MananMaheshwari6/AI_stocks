# Model v2: an experiment that did not replace v1

**Question:** can more features or a different model beat v1 on the same labels?

**Method:** 12 candidates, plus two decision rules, compared by walk-forward on
2019-2023 only (`experiments.py`). The winner was then scored once on the 2024+
test period, and once on 46 sessions after 24 Sep 2026 that were downloaded
after both recipes were fixed (`holdout_check.py`).

**Chosen on 2019-2023:** a two-stage model, P(move) times P(up | move), with the
rule "pick the class furthest above its usual probability".

| | Log-loss (lower is better) | Accuracy | Macro-F1 | MCC |
|---|---|---|---|---|
| **2024 to Sep 2026** v1 | 1.0686 | 39.9% | 0.392 | 0.098 |
| v2 | 1.0645 | 38.4% | 0.360 | 0.111 |
| **After 24 Sep 2026** v1 | 1.0534 | 44.9% | 0.377 | 0.105 |
| v2 | 1.0484 | 32.4% | 0.323 | 0.039 |
| always BUY | - | 44.9% | 0.207 | 0.000 |

Difference v2 minus v1 (95% interval, resampling blocks of days):

| | Log-loss | Accuracy |
|---|---|---|
| 2024 to Sep 2026 | -0.004 (-0.008 to 0.000) | -1.4 pts (-3.1 to +0.3) |
| After 24 Sep 2026 | -0.005 (-0.019 to +0.008) | -12.5 pts (-24.8 to -4.7) |

**Conclusion:** v1 stays. v2's probabilities are not reliably better and its
calls are worse. No candidate showed dependable direction skill: direction AUC
stayed between 0.50 and 0.53, where 0.5 is a coin flip. Price history alone
seems exhausted at this horizon, which is the case for adding news.

On the new sessions v1 only matched "always BUY" on accuracy (44.9%).
46 days is a small sample, so treat those scores as a sanity check.

Both test sets have now been used. Choosing a later model by its score on them
would make that score misleading; use sessions that come after this experiment.
