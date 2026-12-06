
import pandas as pd
import numpy as np
from scipy.stats import linregress, wilcoxon

# Load data
df = pd.read_csv("data/token_generation_timings_run2_clean.csv")
df = df.dropna(subset=["inter_token_latency_ms"])

# Extract prompt IDs
df["prompt_id"] = df["sequence_id"].str.extract(
    r"^([SML]\d{2})_R\d+"
)

if df["prompt_id"].isna().any():
    raise ValueError("Could not identify all prompt IDs.")

# Average repeated runs at each token position
prompt_profiles = (
    df.groupby(["prompt_id", "token_position"])
    ["inter_token_latency_ms"]
    .mean()
    .reset_index()
)

results = []

# Calculate one slope for each prompt
for prompt, part in prompt_profiles.groupby("prompt_id"):
    part = part.sort_values("token_position")

    slope_result = linregress(
        part["token_position"],
        part["inter_token_latency_ms"]
    )

    results.append({
        "prompt_id": prompt,
        "slope_ms_per_token": slope_result.slope,
        "spearman_correlation": part[
            "token_position"
        ].corr(
            part["inter_token_latency_ms"],
            method="spearman"
        )
    })

results = pd.DataFrame(results).sort_values("prompt_id")

slopes = results["slope_ms_per_token"]

print("=== LATENCY SLOPE BY PROMPT ===")
print(results.round(5).to_string(index=False))

print("\n=== PROMPT-LEVEL SLOPE SUMMARY ===")
print("Number of prompts:", len(slopes))
print("Positive slopes:", int((slopes > 0).sum()))
print("Negative slopes:", int((slopes < 0).sum()))
print("Mean slope:", round(slopes.mean(), 6), "ms/token")
print("Median slope:", round(slopes.median(), 6), "ms/token")

# Test whether prompt-level slopes differ from zero
if (slopes != 0).any():
    test = wilcoxon(slopes)

    print("\n=== WILCOXON TEST OF PROMPT SLOPES ===")
    print("Statistic:", round(test.statistic, 4))
    print("P-value:", round(test.pvalue, 6))
