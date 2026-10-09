import pandas as pd
p = pd.read_csv("market_model_test_predictions.csv", parse_dates=["Date"])

# 1) Direction skill: only rows where a real move happened AND the model called a direction
moves = p[(p["label"] != 0) & (p["pred"] != 0)]
print("Directional accuracy:", round((moves["label"] == moves["pred"]).mean(), 4), "n =", len(moves))
print("Base rate (BUY share of real moves):", round((p[p["label"] != 0]["label"] == 1).mean(), 4))

# 2) Does higher confidence mean higher accuracy?
p["conf"] = p[["p_sell", "p_hold", "p_buy"]].max(axis=1)
p["correct"] = (p["label"] == p["pred"])
p["conf_bin"] = pd.qcut(p["conf"], 5)
print(p.groupby("conf_bin", observed=True)["correct"].agg(["mean", "count"]).round(3))