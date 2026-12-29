# `awards-ml-2027`

Classical, leak-free tabular machine learning prediction pipeline for the **2027 awards season**, starting with the **84th Annual Golden Globe Awards (Jan 10, 2027)** across the exact same **7 core film categories** benchmarked in [`golden-globes-2027-swarm`](https://github.com/jnsq4c/golden-globes-2027-swarm):

`Picture – Drama` · `Picture – M/C` · `Director` · `Actor – Drama` · `Actress – Drama` · `Actor – M/C` · `Actress – M/C`

Built for a clean three-way head-to-head calibration test locked before the **Jan 2, 2027 KPMG ballot close**:
**Classical ML (this repo) vs. LLM Voter Swarm (`v1.2.0`) vs. Kalshi / Polymarket.**

---

## Zero-Leakage Firewall

1. **No baseline leakage:** Swarm `v1.2.0`, Kalshi, and Polymarket probabilities are loaded strictly *post-prediction* in `src/eval/head_to_head.py`. They never enter `src/features/` or `src/models/`.
2. **Strict expanding-window time-series CV:** For every evaluation year $Y \in [2010, 2026]$, all models (including regularization `C` and Softmax temperature `T`) are fit strictly on ceremonies `< Y`.
3. **Point-in-time feature discipline:** Golden Globes features use only same-year nominations (never same-year winners), prior Golden Globe career history (`< Y`), and pre-Globes **Cannes, Venice, and Berlin** festivals (`< Y`). Same-season **BAFTA** and **Oscar** results are strictly excluded.
4. **Automated tests:** `tests/test_no_leakage.py` actively mutates same-year winners, future ceremonies, and synthetic BAFTA/Oscar wins and asserts bit-for-bit invariance of the feature matrix.

---

## Out-of-Sample Backtest Scorecard

Evaluated via strict expanding-window CV on `fluzao/film-awards-db` (`scope == "main"`, 1957–2026):

### Full Modern Window (2010–2026, 119 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (`1 / N`) | 1.6431 | 0.15548 | 0.8062 | 19.4% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4738 | 0.14183 | 0.7353 | 41.5% | 0.0271 |
| **Model 1: Regularized Conditional Logit (`GelmanScaler` + Softmax)** ★ | **1.3913** | **0.13627** | **0.7065** | **42.0%** | **0.0277** |
| Model 2: Conservative LightGBM (Shallow Trees + Softmax) | 1.4336 | 0.13898 | 0.7206 | 39.5% | 0.0243 |

### Post-HFPA Expanded Electorate Slice (2024–2026, 21 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (`1 / N`) | 1.7918 | 0.13889 | 0.8333 | 16.7% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4902 | 0.12188 | 0.7313 | 45.2% | 0.0699 |
| **Model 1: Regularized Conditional Logit (`GelmanScaler` + Softmax)** ★ | **1.2909** | **0.11621** | **0.6972** | **38.1%** | **0.0671** |
| Model 2: Conservative LightGBM (Shallow Trees + Softmax) | 1.3838 | 0.11707 | 0.7024 | 42.9% | 0.0826 |

---

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run automated zero-leakage & alignment test suite
.venv/bin/pytest -v

# 3. Run the end-to-end reproducible Golden Globes pipeline
.venv/bin/python scripts/run_globes_pipeline.py
```

### Key Outputs & Documentation
- **2027 Forecast JSON:** [`outputs/globes_2027_ml_predictions.json`](outputs/globes_2027_ml_predictions.json)
- **Three-Way Head-to-Head Report:** [`outputs/GLOBES_2027_HEAD_TO_HEAD.md`](outputs/GLOBES_2027_HEAD_TO_HEAD.md)
- **Plain-English ML Walkthrough:** [`docs/ML_CONCEPTS_WALKTHROUGH.md`](docs/ML_CONCEPTS_WALKTHROUGH.md)

---

## Project Layout & Q1 Extensibility (Oscar Noms Jan 21 & Oscars Mar 14)

```text
awards-ml-2027/
├── configs/
│   └── globes_2027.yaml           # Clone for oscars_noms_2027.yaml / oscars_2027.yaml
├── data/
│   ├── raw/                       # Upstream film-awards-db CSVs + read-only swarm/market snapshots
│   └── processed/                 # Leak-free feature tables & out-of-fold CV predictions
├── src/
│   ├── ingest/                    # Data fetching, main-scope normalization, strict baseline alignment
│   ├── features/                  # Strictly point-in-time feature engineering (33 features)
│   ├── models/                    # Model 0 baselines, Model 1 Conditional Logit, Model 2 LightGBM
│   └── eval/                      # Expanding-window CV, Brier/LogLoss/calibration, head-to-head
├── scripts/
│   └── run_globes_pipeline.py     # Reproducible CLI entrypoint
├── tests/
│   └── test_no_leakage.py         # Automated zero-leakage & firewall tests
├── outputs/
│   ├── globes_2027_ml_predictions.json
│   └── GLOBES_2027_HEAD_TO_HEAD.md
└── docs/
    └── ML_CONCEPTS_WALKTHROUGH.md
```

To extend cleanly to **Oscar Nominations (Jan 21)** and **99th Oscars (Mar 14)** in Q1:
1. Add `configs/oscars_2027.yaml` mapping Oscar categories and updating `firewall.allowed_precursor_awards` to include `Golden Globes` and `BAFTA` (since both resolve *before* final Oscar voting closes!).
2. Keep `src/models/` (`ConditionalLogitModel`, `LightGBMRaceModel`, `calibration.py`) and `src/eval/` (`backtest.py`, `metrics.py`) completely unchanged.
