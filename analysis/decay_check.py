
import pandas as pd

df = pd.read_csv("data/token_generation_timings_run2_clean.csv")

# Exclude first-token latency, which includes prompt processing
df = df.dropna(subset=["inter_token_latency_ms", "token_rate"])

# Compare early and late generation for each sequence
first = df[df["token_position"].between(2, 32)]
last = df[df["token_position"].between(98, 128)]

a = first.groupby("sequence_id")[["inter_token_latency_ms", "token_rate"]].mean()
b = last.groupby("sequence_id")[["inter_token_latency_ms", "token_rate"]].mean()

print("\n=== FIRST QUARTER VS LAST QUARTER ===")
print("Early latency:", round(a["inter_token_latency_ms"].mean(), 3), "ms")
print("Late latency:", round(b["inter_token_latency_ms"].mean(), 3), "ms")
print("Latency change:", round(
    b["inter_token_latency_ms"].mean() -
    a["inter_token_latency_ms"].mean(), 3), "ms")

print("Early rate:", round(a["token_rate"].mean(), 3), "tokens/sec")
print("Late rate:", round(b["token_rate"].mean(), 3), "tokens/sec")

print("\n=== OVERALL POSITION RELATIONSHIP ===")
print("Spearman position vs latency:",
      round(df["token_position"].corr(
          df["inter_token_latency_ms"], method="spearman"), 4))

print("Spearman position vs rate:",
      round(df["token_position"].corr(
          df["token_rate"], method="spearman"), 4))

print("\n=== PER WORKLOAD ===")
for group, part in df.groupby("workload_group"):
    early = part[part["token_position"].between(2, 32)]["inter_token_latency_ms"].mean()
    late = part[part["token_position"].between(98, 128)]["inter_token_latency_ms"].mean()

    print(
        group,
        "| Early:", round(early, 3), "ms",
        "| Late:", round(late, 3), "ms",
        "| Change:", round(late - early, 3), "ms"
    )
