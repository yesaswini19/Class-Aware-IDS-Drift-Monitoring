import pandas as pd

df = pd.read_csv("simulation_results.csv")
df["final_rare_recall"] = pd.to_numeric(df["final_rare_recall"], errors="coerce")
df["retrains"] = pd.to_numeric(df["retrains"], errors="coerce")
df["labels"] = pd.to_numeric(df["labels"], errors="coerce")

summary = df.groupby("strategy").agg(
    runs=("final_rare_recall", "count"),
    avg_recall=("final_rare_recall", "mean"),
    std_recall=("final_rare_recall", "std"),
    avg_retrains=("retrains", "mean"),
    avg_labels=("labels", "mean")
).reset_index()

summary["avg_recall"] *= 100
summary["std_recall"] *= 100
summary.to_csv("statistical_summary_corrected.csv", index=False)

print(summary.to_string(index=False, formatters={
    "avg_recall": "{:.2f}%".format,
    "std_recall": "{:.2f}".format,
    "avg_retrains": "{:.2f}".format,
    "avg_labels": "{:.0f}".format
}))
print("\\nSaved statistical_summary_corrected.csv")
