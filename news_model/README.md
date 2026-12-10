# News model

Reads a headline and a company name, and says whether the news is negative,
neutral or positive **for that company**. "Airtel gains as Vodafone Idea loses
users" is good for one and bad for the other; FinBERT gives one answer for both.

The website shows its output on the News page, and `decision_layer/` uses it as a
safety check on the market model.

## Is it better than FinBERT on Indian news?

Yes, at reading news. Macro-F1 (1.0 is perfect); the last column is our lead over FinBERT with a 95% range.

| Test | Rows | Ours | FinBERT | FinBERT-India | Lead over FinBERT |
|---|---|---|---|---|---|
| SEntFiN test headlines | 2,823 | **0.905** | 0.681 | 0.692 | +0.224 (0.205 to 0.245) |
| ... NIFTY 50 companies only | 250 | **0.892** | 0.655 | 0.793 | +0.237 (0.164 to 0.314) |
| Recent NIFTY 50 headlines, 2024-26 (fresh set) | 250 | **0.854** | 0.711 | 0.778 | +0.142 (0.088 to 0.204) |
| ... without "Stocks to watch" lists | 203 | **0.819** | 0.654 | 0.709 | +0.165 (0.098 to 0.233) |

A check that needs nobody's opinion: the rank correlation between a stock's news
score and its move that day relative to the other stocks, 2024 to March 2026
(7,404 stock-days). Ours 0.365, FinBERT 0.312, FinBERT-India 0.303. Lead over
FinBERT +0.053 (0.039 to 0.068).

## Does it predict prices?

No, and neither does FinBERT. From the next market open onward:

| | Ours | FinBERT |
|---|---|---|
| Correlation with the next day | 0.005 | -0.010 |
| Correlation with the next 5 days | -0.010 | -0.011 |

A model trained on 2020-22 to turn news into "will it beat the other stocks over
5 days" scores AUC 0.511 (0.5 is guessing), and news does not improve the
forecast of unusually big moves (0.615 with news, 0.618 without). By the next
open the news is already in the price. Use the score to explain moves, not to
claim better predictions.

## Read the results with care

- The 2 x 250 recent headlines were labelled by an AI assistant (Claude) before
  any model was run on them, not by people. Check them by filling `human_check`
  in `data/news/recent_nifty50_labels_*.csv`.
- The first version, trained on SEntFiN only, did **not** beat FinBERT on recent
  headlines (0.729 vs 0.766) because it read lists such as "Stocks to watch:
  Infosys, SBI" as good news (`reports/news_v1/sentiment_before_adapting.json`).
  The fix was designed and chosen on 2020-2023 data. Recent set 1 revealed the
  problem, so set 2 was drawn and labelled before the fix; only set 2 is fresh.
  The 2024+ price comparison had also been seen once before the fix.
- News has a date but no time, so a headline is assumed known only after that
  day's close. Faster use of news cannot be tested with this data.
- FinBERT had no Indian training; FinBERT-India is the fairer rival.

## Live news

`.venv/Scripts/python -m news_model.live_news` collects headlines from the public
RSS feeds of six publishers and scores them. Everything is kept in
`data/news/live.db`, with the time we first saw each headline.

Feeds hold only a day or two, so Windows runs it every 30 minutes:
`python -m news_model.schedule install` (also `status` and `remove`). If that task
is missing, the website's API starts a collection itself when one is overdue.

First live check, 8-10 December 2026: 50 (headline, company) pairs, labelled by
Claude before scoring. Right: ours 36, FinBERT 34, FinBERT-India 33. Far too few
to separate the models; this shows the pipeline works, not which is better.
Seen misses: partnerships and deals called neutral, "subdued premium growth"
called positive.

## How it was built

1. `clean_news.py`: 311,055 articles to 49,214 (headline, company) rows.
2. `train_sentiment.py`: four start models; DeBERTa-v3 was best on validation (0.896; RoBERTa 0.891, FinBERT 0.884, FinBERT without the company name 0.820).
3. `adapt.py`: adds 2,000 list headlines (neutral) and 8,000 ordinary ones from
   2020-22, labelled by the average of step 2 and FinBERT. Chosen on 2023.
4. `evaluate_sentiment.py` and `impact.py`: the tests above. `freeze.py`: the record in `models/news_v1/manifest.json`.

Run each with `.venv/Scripts/python -m news_model.<name>` (packages: `requirements.txt` here).
The trained weights (about 740 MB) and the news text are not in git.

## Data

- SEntFiN 1.0 (Sinha et al.), github.com/pyRis/SEntFiN, MIT licence.
- Six Year Indian Stock Market Dataset, huggingface.co/datasets/mveen3/Six_Year_Indian_Stock_Market_Dataset-News_and_Ticker. Research use only; the text belongs to the publishers.
