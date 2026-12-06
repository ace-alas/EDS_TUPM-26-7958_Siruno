
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

df = pd.read_csv("data/token_generation_timings_run2_clean.csv")
df = df.dropna(subset=["inter_token_latency_ms"])

early = df[df["token_position"].between(2, 32)]
late = df[df["token_position"].between(98, 128)]

early_means = early.groupby("sequence_id")["inter_token_latency_ms"].mean()
late_means = late.groupby("sequence_id")["inter_token_latency_ms"].mean()

paired = pd.concat(
    [early_means.rename("early"), late_means.rename("late")],
    axis=1
).dropna()

difference = paired["late"] - paired["early"]

print("Number of paired sequences:", len(paired))
print("Mean increase:", round(difference.mean(), 4), "ms")
print("Median increase:", round(difference.median(), 4), "ms")
print("Sequences with increased latency:", int((difference > 0).sum()))
print("Sequences with decreased latency:", int((difference < 0).sum()))

w = wilcoxon(paired["late"], paired["early"])
t = ttest_rel(paired["late"], paired["early"])

print("\nWilcoxon signed-rank test")
print("Statistic:", round(w.statistic, 4))
print("P-value:", round(w.pvalue, 6))

print("\nPaired t-test")
print("Statistic:", round(t.statistic, 4))
print("P-value:", round(t.pvalue, 6))
