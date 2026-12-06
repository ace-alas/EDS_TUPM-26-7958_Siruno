
import pandas as pd
from scipy.stats import wilcoxon, spearmanr, linregress

# Load the clean dataset
df = pd.read_csv("data/token_generation_timings_run2_clean.csv")
df = df.dropna(subset=["inter_token_latency_ms"])

# Extract prompt identity from sequence_id.
# Example: S01_R01_xxxxx -> S01
df["prompt_id"] = df["sequence_id"].str.extract(
    r"^([SML]\d{2})_R\d+"
)

if df["prompt_id"].isna().any():
    raise ValueError(
        "Some prompt IDs could not be extracted. "
        "Check the sequence_id format."
    )

print("Total sequences:", df["sequence_id"].nunique())
print("Total prompts:", df["prompt_id"].nunique())

# --------------------------------------------------
# 1. EARLY VS LATE: AVERAGE REPEATS WITHIN EACH PROMPT
# --------------------------------------------------

early = df[df["token_position"].between(2, 32)]
late = df[df["token_position"].between(98, 128)]

# Calculate early and late means for each sequence
early_seq = early.groupby("sequence_id")[
    "inter_token_latency_ms"
].mean()

late_seq = late.groupby("sequence_id")[
    "inter_token_latency_ms"
].mean()

paired_seq = pd.concat(
    [early_seq.rename("early"), late_seq.rename("late")],
    axis=1
).dropna()

# Attach prompt identity, then average the four repeats
sequence_prompts = (
    df[["sequence_id", "prompt_id"]]
    .drop_duplicates()
    .set_index("sequence_id")
)

paired_seq = paired_seq.join(sequence_prompts)

prompt_results = paired_seq.groupby("prompt_id")[
    ["early", "late"]
].mean()

prompt_results["change_ms"] = (
    prompt_results["late"] - prompt_results["early"]
)

print("\n=== PROMPT-LEVEL EARLY VS LATE ===")
print(prompt_results.round(3).to_string())

print("\nMean prompt-level increase:",
      round(prompt_results["change_ms"].mean(), 4), "ms")

print("Prompts with increased latency:",
      int((prompt_results["change_ms"] > 0).sum()))

print("Prompts with decreased latency:",
      int((prompt_results["change_ms"] < 0).sum()))

if (prompt_results["change_ms"] != 0).any():
    test = wilcoxon(
        prompt_results["late"],
        prompt_results["early"]
    )
    print("\nPrompt-level Wilcoxon test")
    print("Statistic:", round(test.statistic, 4))
    print("P-value:", round(test.pvalue, 6))

# --------------------------------------------------
# 2. LATENCY TREND ACROSS ALL 128 TOKEN POSITIONS
# --------------------------------------------------

position_means = (
    df.groupby("token_position")["inter_token_latency_ms"]
    .mean()
    .sort_index()
)

positions = position_means.index.to_numpy()
latencies = position_means.to_numpy()

rho, spearman_p = spearmanr(positions, latencies)
regression = linregress(positions, latencies)

print("\n=== ALL-POSITION LATENCY TREND ===")
print("Mean latency at position 2:",
      round(position_means.loc[2], 3), "ms")

print("Mean latency at position 128:",
      round(position_means.loc[128], 3), "ms")

print("Spearman correlation:", round(rho, 4))
print("Spearman p-value:", round(spearman_p, 6))

print("Linear slope:",
      round(regression.slope, 5), "ms per token position")

print("Linear regression p-value:",
      round(regression.pvalue, 6))

# --------------------------------------------------
# 3. TREND WITHIN EACH PROMPT
# --------------------------------------------------

print("\n=== POSITION TREND BY PROMPT ===")

for prompt, part in df.groupby("prompt_id"):
    profile = (
        part.groupby("token_position")["inter_token_latency_ms"]
        .mean()
        .sort_index()
    )

    result = spearmanr(profile.index, profile.values)

    print(
        prompt,
        "| Spearman:", round(result.statistic, 4),
        "| p-value:", round(result.pvalue, 6)
    )
