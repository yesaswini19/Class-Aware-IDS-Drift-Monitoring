import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("simulation_results.csv")
required = {"strategy", "first_alarm", "true_degrade_t", "final_rare_recall", "retrains", "labels"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"CSV is missing columns: {sorted(missing)}")

df["first_alarm_num"] = pd.to_numeric(df["first_alarm"], errors="coerce")
df["true_degrade_t"] = pd.to_numeric(df["true_degrade_t"], errors="coerce")
df["final_rare_recall"] = pd.to_numeric(df["final_rare_recall"], errors="coerce")
df["retrains"] = pd.to_numeric(df["retrains"], errors="coerce")
df["labels"] = pd.to_numeric(df["labels"], errors="coerce")
df["recall_percent"] = df["final_rare_recall"] * 100
df["detection_delay"] = df["first_alarm_num"] - df["true_degrade_t"]

order = ["never_retrain", "ks_retrain", "audit_random", "audit_class_aware"]
order = [s for s in order if s in df["strategy"].unique()]
labels = [s.replace("_", " ").title() for s in order]

def save_bar(column, title, ylabel, filename, scale=1):
    means = df.groupby("strategy")[column].mean().reindex(order) * scale
    ax = means.plot(kind="bar", figsize=(9, 5))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Strategy")
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

save_bar("recall_percent", "Average final rare-class recall", "Recall (%)",
         "graph1_rare_class_recall.png")
save_bar("detection_delay", "Average detection delay after true degradation",
         "Delay (stream records)", "graph2_detection_delay.png")
save_bar("retrains", "Average number of retraining events", "Retraining events",
         "graph3_retraining_count.png")
save_bar("labels", "Average number of labels used", "Labels",
         "graph4_label_usage.png")

data = [df.loc[df["strategy"] == s, "recall_percent"].dropna().values for s in order]
plt.figure(figsize=(9, 5))
plt.boxplot(data, tick_labels=labels)
plt.title("Variation in final rare-class recall across seeds")
plt.ylabel("Rare-class recall (%)")
plt.xlabel("Strategy")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("graph5_recall_variation.png", dpi=200)
plt.close()

print("Created 5 graphs: graph1_rare_class_recall.png through graph5_recall_variation.png")
