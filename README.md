# AIP-04 — Token Generation Decay Analytics

A Flask research dashboard for Pillar 8, Concept 4. This project retains the uploaded Flask, Flask-Login, Flask-WTF, SQLAlchemy, SQLite, templates, and visual design foundation, while replacing the previous AIP-03 student-performance analysis with a per-token inference-timing pipeline.

## Dataset status — collection required

No measured AIP-04 dataset was included in the uploaded project. The application therefore does **not** show fabricated values. Generate the dataset on the computer used for the experiment:

```powershell
# Activate your existing virtual environment first
python -m pip install -r requirements-benchmark.txt
python collect_token_timings.py
```

The first collection downloads the open GPT-2 model weights from Hugging Face. The default run records 48 generated tokens for each of three prompts in each of three prompt-length groups, repeated twice (18 sequences). You can adjust the run:

```powershell
python collect_token_timings.py --tokens 64 --repeats 3
```

The output is `data/token_generation_timings.csv`. It is locally measured on your machine, not a pre-existing benchmark dataset. Timing values vary with hardware, software versions, and system load. Do not combine measurements from different computers without recording that distinction.

### Dataset fields

- `sequence_id`: unique prompt/repetition sequence identifier.
- `token_position`: generated-token position, starting at 1.
- `timestamp_ms`: elapsed milliseconds since the generation sequence started.
- `first_token_latency_ms`: time to first token (TTFT), populated only for token position 1.
- `inter_token_latency_ms`: interval since the previous generated token; blank for position 1.
- `token_rate`: 1000 / inter-token latency, in tokens per second; blank for position 1.
- `workload_group`: short, medium, or long prompt group.
- `model_name`, `input_token_count`, `generated_token_id`: provenance and measurement metadata.

The first token's time includes prompt processing and is treated as TTFT, not an inter-token interval. The rate analysis uses positions 2 onward. The collection script performs greedy next-token decoding and records a timestamp after each token is selected. This is a local educational benchmark and is not equivalent to a production serving stack's network-stream timing.

## Dataset provenance and approval

- Model: `openai-community/gpt2` on Hugging Face: https://huggingface.co/openai-community/gpt2
- Provider: Hugging Face model repository; download occurs through the Transformers library.
- License: review the current model-card/license terms before redistribution; the project does not bundle model weights.
- Collection method: local per-token instrumentation in `collect_token_timings.py` using a monotonic high-resolution clock.
- Proposed unique subset: the selected `model_name` (GPT-2). Proposed comparison groups: short, medium, and long prompts. These choices should be submitted for instructor approval before being described as approved in the final paper.

## Setup

Python 3.10+ recommended. Your current Python 3.13 installation may require a compatible PyTorch wheel; if installation fails, use a Python version supported by the current PyTorch release and create a fresh virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Set a persistent secret key before deployment:

```powershell
$env:SECRET_KEY = "replace-with-a-long-random-secret"
```

Run the app:

```powershell
python app.py
```

Open `http://127.0.0.1:5000`, register, and sign in. Research routes and output files are protected by Flask-Login.

## Analysis pipeline

`analysis/pipeline.py` contains functions for loading, filtering, cleaning, descriptive statistics, IQR outlier assessment, Spearman correlation, workload-group comparison, token-position profiling, static graph generation, animation generation, and export.

The dashboard produces:

1. Inter-token latency distribution.
2. Token generation rate by workload group.
3. Mean token generation rate across token positions.
4. Animation 1: progressive reveal of the token-position rate profile.
5. Animation 2: progressive reveal of measured sequence observations.

Outputs are written to `outputs/cleaned_token_timings.csv`, `outputs/tables/analysis_results.json`, `outputs/static/`, and `outputs/animations/`.

## Statistical conventions

- Descriptive statistics: count, mean, median, sample standard deviation and variance (`ddof=1`), skewness, range, and IQR.
- Outliers: 1.5 × IQR rule; flagged and counted, not automatically removed.
- Correlation: Spearman rank correlation among token position, inter-token latency, and token rate. Constant columns can produce undefined coefficients.
- Group comparisons: short, medium, and long prompt groups; report group sizes and sequence counts.
- Token rate: 1000 / ITL in tokens per second. First-token latency is kept separate.

## Before submission

1. Obtain instructor approval for the dataset plan, unique subset, and comparison groups.
2. Run the collection script and preserve the original CSV and collection settings.
3. Confirm that the same measured dataset and definitions are used in the dashboard and IEEE paper.
4. Re-run the pipeline after changing the CSV.
5. Test registration, duplicate registration, login failures, logout, protected routes, refresh, CSV download, and both animation controls.
6. Record computer hardware, OS, Python, PyTorch, Transformers, and model version in the paper; explain that timing values are environment-dependent.
7. Do not commit `.venv`, account databases, secret keys, or downloaded model caches.
