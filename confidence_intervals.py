import pandas as pd
from scipy import stats

df = pd.read_csv("simulation_results.csv")
df["final_rare_recall"] = pd.to_numeric(df["final_rare_recall"], errors="coerce")

rows = []
for strategy, group in df.groupby("strategy"):
    values = group["final_rare_recall"].dropna().values * 100
    n = len(values)
    mean = values.mean()
    if n > 1:
        sem = stats.sem(values)
        margin = stats.t.ppf(0.975, n - 1) * sem
        lower, upper = mean - margin, mean + margin
    else:
        lower = upper = float("nan")
    rows.append({
        "strategy": strategy,
        "n": n,
        "mean_recall_percent": mean,
        "lower_95_percent": lower,
        "upper_95_percent": upper
    })

result = pd.DataFrame(rows)
result.to_csv("confidence_intervals_corrected.csv", index=False)
print(result.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("\\nSaved confidence_intervals_corrected.csv")
print("Note: these are t-based 95% confidence intervals across simulation seeds.")
