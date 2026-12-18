import pandas as pd
from scipy.stats import ttest_rel

# Load results containing explicit seed IDs
df = pd.read_csv("simulation_results.csv")

required = {"seed", "strategy", "final_rare_recall"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"CSV is missing required columns: {sorted(missing)}. Run sim_corrected.py first.")

random = (
    df[df["strategy"] == "audit_random"]
    .set_index("seed")["final_rare_recall"]
)
class_aware = (
    df[df["strategy"] == "audit_class_aware"]
    .set_index("seed")["final_rare_recall"]
)

paired = pd.concat([random.rename("random"), class_aware.rename("class_aware")], axis=1).dropna().sort_index()
if len(paired) < 2:
    raise ValueError("Need at least two matching seeds for a paired t-test.")

statistic, p_value = ttest_rel(paired["class_aware"], paired["random"])
differences = paired["class_aware"] - paired["random"]

print("PAIRED T-TEST: CLASS-AWARE VS RANDOM AUDIT")
print("-------------------------------------------")
print("Matched seeds:", len(paired))
print("Random audit mean:", round(paired["random"].mean() * 100, 2), "%")
print("Class-aware mean:", round(paired["class_aware"].mean() * 100, 2), "%")
print("Mean paired improvement:", round(differences.mean() * 100, 2), "percentage points")
print("T-statistic:", round(statistic, 4))
print("P-value:", round(p_value, 4))

if p_value < 0.05:
    print("Result: statistically significant difference at the 0.05 level.")
else:
    print("Result: no statistically significant difference at the 0.05 level.")

print("\nPaired differences by seed (percentage points):")
print((differences * 100).round(2).to_string())
