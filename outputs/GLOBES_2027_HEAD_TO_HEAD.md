# 84th Golden Globes (2027) — Classical ML vs. LLM Swarm (`v1.2.0`) vs. Prediction Markets

- **Ceremony:** 84th Annual Golden Globe Awards (2027-01-10; KPMG ballot lock 2027-01-02)
- **Primary ML Model (selected by out-of-sample CV Log Loss):** `Model 1: Regularized Logistic Regression (Conditional Logit)`
- **Zero-Leakage Firewall:** Trained strictly on 1957–2026 Golden Globes film history + pre-Globes Cannes/Venice/Berlin festivals. Zero BAFTA/Oscar same-season features; zero Swarm/Kalshi/Polymarket inputs.
- **Note on Market Quotes:** Raw Kalshi YES prices sum to ~104%–112% per category due to spread/vig (matching `golden-globes-2027-swarm`'s benchmark convention); Polymarket shows `—` where no verified direct quote existed on the Dec 24, 2026 snapshot.

---

## 1. Historical Out-of-Sample Backtest Scorecard

Every ceremony from **2010 to 2026** (17 ceremonies, 119 races) was predicted **strictly out-of-sample** by training only on ceremonies `< Y` (including inner-CV regularization & Softmax temperature tuning).

### Full Modern Window (2010–2026, 119 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (1/N) | 1.6431 | 0.15548 | 0.8062 | 19.4% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4738 | 0.14183 | 0.7353 | 41.5% | 0.0271 |
| Model 1: Regularized Logistic Regression (Conditional Logit) ★ | 1.3913 | 0.13627 | 0.7065 | 42.0% | 0.0277 |
| Model 2: LightGBM (Shallow Trees + Softmax) | 1.4336 | 0.13898 | 0.7206 | 39.5% | 0.0243 |

### Post-HFPA Expanded Electorate Slice (2024–2026, 21 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (1/N) | 1.7918 | 0.13889 | 0.8333 | 16.7% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4902 | 0.12188 | 0.7313 | 45.2% | 0.0699 |
| Model 1: Regularized Logistic Regression (Conditional Logit) ★ | 1.2909 | 0.11621 | 0.6972 | 38.1% | 0.0671 |
| Model 2: LightGBM (Shallow Trees + Softmax) | 1.3838 | 0.11707 | 0.7024 | 42.9% | 0.0826 |

### Calibration Check — Model 1: Regularized Logistic Regression (Conditional Logit) (2010–2026 Out-of-Sample)

| Predicted Win % Bucket | Nominees | Mean Predicted % | Actual Win % | Calibration Gap (Actual − Pred) |
|---|---:|---:|---:|---:|
| 0%–10% | 161 | 6.4% | 4.3% | -2.0 pp |
| 10%–20% | 229 | 14.6% | 13.5% | -1.1 pp |
| 20%–35% | 146 | 26.2% | 31.5% | +5.3 pp |
| 35%–50% | 58 | 41.0% | 36.2% | -4.8 pp |
| 50%–100% | 23 | 57.4% | 60.9% | +3.5 pp |

---

## 2. 2027 Three-Way Alignment Overview

- **Top-1 Leader Agreement (ML vs. Kalshi):** **3 / 7** categories
- **Top-1 Leader Agreement (ML vs. Swarm `v1.2.0`):** **4 / 7** categories
- **Mean Absolute Difference (ML vs. Kalshi raw / vig-free):** 15.74 pp / 14.93 pp
- **Mean Absolute Difference (ML vs. Swarm `v1.2.0`):** 18.35 pp

---

## 3. Category-by-Category 2027 Head-to-Head Forecast

### Picture – Drama

**Leaders:** ML = **La bola negra** (63.5%) | Swarm v1.2.0 = **La bola negra** | Kalshi = **The Odyssey**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **La bola negra** | La bola negra | **63.5%** | 63.5% / 28.8% | 53.0% | 47.0% | 42.0% | +21.5 pp (vs Poly) | +0.54 Picture missing Dir+SP (0); +0.47 Fest Best Director win (1); +0.45 Director nod (1) |
| **The Odyssey** | The Odyssey | **21.4%** | 21.4% / 43.2% | 47.0% | 54.0% | 42.0% | -32.6 pp (vs Kalshi) | +0.54 Noms z-score vs field (1.45); +0.54 Picture missing Dir+SP (0); -0.52 Non-English nod (0) |
| **All of a Sudden** | All of a Sudden | **9.3%** | 9.3% / 10.1% | 0.0% | 3.0% | 2.0% | +9.3 pp (vs Swarm) | +0.54 Picture missing Dir+SP (0); +0.26 Non-English nod (1); -0.23 Director nod (0) |
| **Possible Love** | Possible Love | **3.6%** | 3.6% / 8.4% | 0.0% | 4.0% | 6.0% | +3.6 pp (vs Swarm) | -0.69 Major fest Jury Prize (1); +0.54 Picture missing Dir+SP (0); +0.26 Non-English nod (1) |
| **Fjord** | Fjord | **1.4%** | 1.4% / 5.5% | 0.0% | 1.0% | 6.0% | -4.6 pp (vs Poly) | -1.08 Picture missing Dir+SP (1); +0.26 Missing Dir+Screenplay (1); +0.26 Non-English nod (1) |
| **Club Kid** | Club Kid | **0.8%** | 0.8% / 3.9% | 0.0% | 2.0% | 2.0% | -1.2 pp (vs Kalshi) | -1.08 Picture missing Dir+SP (1); -0.54 Noms z-score vs field (-1.45); -0.52 Non-English nod (0) |

### Picture – M/C

**Leaders:** ML = **The Invite** (35.5%) | Swarm v1.2.0 = **The Invite** | Kalshi = **The Invite**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **The Invite** | The Invite | **35.5%** | 35.5% / 34.0% | 57.0% | 50.0% | 44.0% | -21.5 pp (vs Swarm) | +0.81 Picture missing Dir+SP (0); +0.51 Noms z-score vs field (1.36); -0.41 Acting noms count (4) |
| **The Debut** | The Debut | **34.0%** | 34.0% / 28.7% | 0.0% | 4.0% | — | +34.0 pp (vs Swarm) | +0.81 Picture missing Dir+SP (0); +0.34 Director nod (1); +0.32 Noms z-score vs field (0.85) |
| **Wild Horse Nine** | Wild Horse Nine | **25.8%** | 25.8% / 21.2% | 34.0% | 36.0% | — | -10.2 pp (vs Kalshi) | +0.81 Picture missing Dir+SP (0); -0.48 Cannes/Venice/Berlin Comp (1); +0.40 Fest prize vs rivals (0.83) |
| **Obsession** | Obsession | **1.8%** | 1.8% / 5.7% | 0.0% | 2.0% | 2.0% | +1.8 pp (vs Swarm) | -0.81 Picture missing Dir+SP (1); -0.34 Director nod (0); -0.25 Noms z-score vs field (-0.68) |
| **Project Hail Mary** | Project Hail Mary | **1.8%** | 1.8% / 5.7% | 9.0% | 7.0% | — | -7.2 pp (vs Swarm) | -0.81 Picture missing Dir+SP (1); -0.34 Director nod (0); -0.25 Noms z-score vs field (-0.68) |
| **I Play Rocky** | I Play Rocky | **1.3%** | 1.3% / 4.6% | 0.0% | 5.0% | — | -3.7 pp (vs Kalshi) | -0.81 Picture missing Dir+SP (1); -0.44 Noms z-score vs field (-1.19); -0.34 Director nod (0) |

### Director

**Leaders:** ML = **Ambrossi & Calvo** (39.4%) | Swarm v1.2.0 = **Christopher Nolan** | Kalshi = **Christopher Nolan**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Ambrossi & Calvo** | La bola negra | **39.4%** | 39.4% / 24.3% | 13.0% | 24.0% | 25.0% | +26.4 pp (vs Swarm) | +0.65 Non-English nod (1); -0.48 Post-HFPA Non-English (1); +0.47 Fest Best Director win (1) |
| **Christopher Nolan** | The Odyssey | **16.4%** | 16.4% / 21.5% | 87.0% | 71.0% | 72.0% | -70.6 pp (vs Swarm) | +0.47 Noms z-score vs field (1.27); -0.32 Acting noms count (4); +0.24 Gap to top-nom film (0) |
| **Jesse Eisenberg** | The Debut | **15.9%** | 15.9% / 13.1% | 0.0% | 2.0% | — | +15.9 pp (vs Swarm) | +0.29 Overdue veteran (3+ noms, 0 wins) (1); +0.19 Cannes/Venice/Berlin Comp (0); -0.16 Fest prize vs rivals (-0.33) |
| **Olivia Wilde** | The Invite | **13.0%** | 13.0% / 19.0% | 0.0% | 5.0% | 5.0% | +13.0 pp (vs Swarm) | -0.32 Acting noms count (4); +0.22 Other Act/Dir nod (vote split) (1); +0.19 Cannes/Venice/Berlin Comp (0) |
| **Martin McDonagh** | Wild Horse Nine | **10.3%** | 10.3% / 15.7% | 0.0% | 3.0% | 10.5% | +10.3 pp (vs Swarm) | -0.38 Cannes/Venice/Berlin Comp (1); +0.32 Fest prize vs rivals (0.67); -0.16 Noms z-score vs field (-0.42) |
| **Alejandro G. Inarritu** | Digger | **4.9%** | 4.9% / 6.4% | 0.0% | 4.0% | 10.0% | -5.1 pp (vs Poly) | -0.63 Noms z-score vs field (-1.69); -0.32 Gap to top-nom film (-7); -0.32 Total GG noms (2) |

### Actor – Drama

**Leaders:** ML = **Matt Damon** (51.0%) | Swarm v1.2.0 = **Andrew Scott** | Kalshi = **Andrew Scott**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Matt Damon** | The Odyssey | **51.0%** | 51.0% / 45.1% | 15.0% | 12.0% | — | +39.0 pp (vs Kalshi) | +0.70 Noms z-score vs field (1.87); -0.66 Noms share in race (0.47); +0.57 Director nod (1) |
| **Sebastian Stan** | Fjord | **21.1%** | 21.1% / 20.1% | 0.0% | 3.0% | 3.0% | +21.1 pp (vs Swarm) | +0.65 Non-English nod (1); -0.48 Post-HFPA Non-English (1); +0.40 Fest prize vs rivals (0.83) |
| **Pedro Pascal** | Behemoth! | **10.3%** | 10.3% / 9.1% | 0.0% | 1.0% | — | +10.3 pp (vs Swarm) | +0.19 Cannes/Venice/Berlin Comp (0); -0.14 Acting w/ Picture nod (0); -0.13 Non-English nod (0) |
| **Andrew Scott** | Elsinore | **6.9%** | 6.9% / 8.7% | 81.0% | 78.0% | 82.0% | -75.1 pp (vs Poly) | -0.26 Noms z-score vs field (-0.69); +0.24 Noms share in race (0.05); +0.19 Cannes/Venice/Berlin Comp (0) |
| **John Turturro** | The Only Living Pickpocket In New York | **6.9%** | 6.9% / 8.7% | 4.0% | 9.0% | — | +2.9 pp (vs Swarm) | -0.26 Noms z-score vs field (-0.69); +0.24 Noms share in race (0.05); +0.19 Cannes/Venice/Berlin Comp (0) |
| **Robert Pattinson** | Primetime | **3.8%** | 3.8% / 8.3% | 0.0% | 4.0% | 3.0% | +3.8 pp (vs Swarm) | -0.38 Cannes/Venice/Berlin Comp (1); -0.26 Noms z-score vs field (-0.69); +0.24 Noms share in race (0.05) |

### Actress – Drama

**Leaders:** ML = **Virginie Efira** (56.7%) | Swarm v1.2.0 = **Jeon Do-yeon** | Kalshi = **Jeon Do-yeon**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Virginie Efira** | All of a Sudden | **56.7%** | 56.7% / 43.6% | 1.0% | 9.0% | 10.0% | +55.7 pp (vs Swarm) | +0.62 Fest Acting prize win (1); +0.47 Noms z-score vs field (1.25); +0.39 Non-English nod (1) |
| **Renate Reinsve** | Fjord | **15.5%** | 15.5% / 16.7% | 0.0% | 2.0% | 4.0% | +15.5 pp (vs Swarm) | +0.39 Non-English nod (1); -0.31 Fest Acting prize win (0); -0.29 Post-HFPA Non-English (1) |
| **Sandra Huller** | Rose | **10.4%** | 10.4% / 7.7% | 3.0% | 19.0% | 18.0% | -8.6 pp (vs Kalshi) | +0.62 Fest Acting prize win (1); -0.39 Non-English nod (0); -0.33 Noms z-score vs field (-0.90) |
| **Jeon Do-yeon** | Possible Love | **7.9%** | 7.9% / 20.9% | 96.0% | 75.0% | 69.0% | -88.1 pp (vs Swarm) | -0.69 Major fest Jury Prize (1); +0.39 Non-English nod (1); -0.31 Fest Acting prize win (0) |
| **Emily Blunt** | Disclosure Day | **7.1%** | 7.1% / 6.1% | 0.0% | 1.5% | — | +7.1 pp (vs Swarm) | +0.48 Cannes/Venice/Berlin Comp (0); -0.39 Non-English nod (0); -0.33 Noms z-score vs field (-0.90) |
| **Lea Seydoux** | Gentle Monster | **2.4%** | 2.4% / 5.1% | 0.0% | 2.0% | 2.0% | +2.4 pp (vs Swarm) | -0.39 Non-English nod (0); -0.33 Noms z-score vs field (-0.90); -0.32 Fest prize vs rivals (-0.67) |

### Actor – M/C

**Leaders:** ML = **John Malkovich** (51.8%) | Swarm v1.2.0 = **John Malkovich** | Kalshi = **John Malkovich**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **John Malkovich** | Wild Horse Nine | **51.8%** | 51.8% / 26.3% | 98.0% | 88.0% | 86.0% | -46.2 pp (vs Swarm) | +0.77 Fest Acting prize win (1); -0.48 Cannes/Venice/Berlin Comp (1); +0.40 Fest prize vs rivals (0.83) |
| **Seth Rogen** | The Invite | **25.6%** | 25.6% / 37.8% | 0.0% | 2.0% | 2.0% | +25.6 pp (vs Swarm) | +0.63 Noms z-score vs field (1.70); -0.41 Acting noms count (4); +0.34 Director nod (1) |
| **Ryan Gosling** | Project Hail Mary | **9.2%** | 9.2% / 12.5% | 2.0% | 2.0% | — | +7.2 pp (vs Kalshi) | -0.34 Director nod (0); +0.21 Prior GG winner (1); +0.20 Missing Dir+Screenplay (1) |
| **Anthony Ippolito** | I Play Rocky | **5.0%** | 5.0% / 9.2% | 0.0% | 11.0% | — | -6.0 pp (vs Kalshi) | -0.34 Director nod (0); -0.32 Noms z-score vs field (-0.85); +0.20 Missing Dir+Screenplay (1) |
| **Tom Cruise** | Digger | **4.5%** | 4.5% / 7.6% | 0.0% | 3.0% | 3.0% | +4.5 pp (vs Swarm) | +0.34 Director nod (1); -0.32 Noms z-score vs field (-0.85); -0.29 Acting w/ Picture nod (0) |
| **Yura Borisov** | Artificial | **3.8%** | 3.8% / 6.7% | 0.0% | 1.5% | — | +3.8 pp (vs Swarm) | -0.34 Director nod (0); -0.29 Acting w/ Picture nod (0); +0.20 Missing Dir+Screenplay (1) |

### Actress – M/C

**Leaders:** ML = **Julianne Moore** (44.4%) | Swarm v1.2.0 = **Julianne Moore** | Kalshi = **Julianne Moore**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Julianne Moore** | The Debut | **44.4%** | 44.4% / 35.7% | 78.0% | 88.0% | — | -43.6 pp (vs Kalshi) | +0.45 Director nod (1); +0.39 Noms z-score vs field (1.04); -0.32 Noms share in race (0.32) |
| **Olivia Wilde** | The Invite | **28.2%** | 28.2% / 30.4% | 0.0% | 3.0% | — | +28.2 pp (vs Swarm) | +0.53 Noms z-score vs field (1.41); +0.45 Director nod (1); -0.44 Acting noms count (4) |
| **Inde Navarrette** | Obsession | **11.9%** | 11.9% / 15.0% | 22.0% | 14.0% | — | -10.1 pp (vs Swarm) | -0.23 Director nod (0); +0.21 Acting w/ Picture nod (1); +0.13 Missing Dir+Screenplay (1) |
| **Olivia Colman** | Wicker | **6.0%** | 6.0% / 6.0% | 0.0% | 1.5% | — | +6.0 pp (vs Swarm) | -0.30 Noms z-score vs field (-0.80); +0.24 Noms share in race (0.05); -0.23 Director nod (0) |
| **Zendaya** | The Drama | **4.8%** | 4.8% / 6.5% | 0.0% | 3.0% | 3.0% | +4.8 pp (vs Swarm) | -0.30 Noms z-score vs field (-0.80); +0.24 Noms share in race (0.05); -0.23 Director nod (0) |
| **Hannah Einbinder** | Teenage Sex and Death at Camp Miasma | **4.7%** | 4.7% / 6.4% | 0.0% | 2.0% | — | +4.7 pp (vs Swarm) | -0.30 Noms z-score vs field (-0.80); +0.24 Noms share in race (0.05); -0.23 Director nod (0) |

---

## 4. Largest 2027 Disagreements (ML vs. Swarm `v1.2.0` & Kalshi)

| Rank | Category | Nominee (Film) | ML % | Swarm % | Kalshi % | ML − Kalshi | ML − Swarm | Top ML Drivers |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | Actress – Drama | **Jeon Do-yeon** (Possible Love) | 7.9% | 96.0% | 75.0% | -67.1 pp | -88.1 pp | -0.69 Major fest Jury Prize (1); +0.39 Non-English nod (1); -0.31 Fest Acting prize win (0) |
| 2 | Actor – Drama | **Andrew Scott** (Elsinore) | 6.9% | 81.0% | 78.0% | -71.1 pp | -74.1 pp | -0.26 Noms z-score vs field (-0.69); +0.24 Noms share in race (0.05); +0.19 Cannes/Venice/Berlin Comp (0) |
| 3 | Director | **Christopher Nolan** (The Odyssey) | 16.4% | 87.0% | 71.0% | -54.6 pp | -70.6 pp | +0.47 Noms z-score vs field (1.27); -0.32 Acting noms count (4); +0.24 Gap to top-nom film (0) |
| 4 | Actress – Drama | **Virginie Efira** (All of a Sudden) | 56.7% | 1.0% | 9.0% | +47.7 pp | +55.7 pp | +0.62 Fest Acting prize win (1); +0.47 Noms z-score vs field (1.25); +0.39 Non-English nod (1) |
| 5 | Actor – M/C | **John Malkovich** (Wild Horse Nine) | 51.8% | 98.0% | 88.0% | -36.2 pp | -46.2 pp | +0.77 Fest Acting prize win (1); -0.48 Cannes/Venice/Berlin Comp (1); +0.40 Fest prize vs rivals (0.83) |
| 6 | Actress – M/C | **Julianne Moore** (The Debut) | 44.4% | 78.0% | 88.0% | -43.6 pp | -33.6 pp | +0.45 Director nod (1); +0.39 Noms z-score vs field (1.04); -0.32 Noms share in race (0.32) |
| 7 | Actor – Drama | **Matt Damon** (The Odyssey) | 51.0% | 15.0% | 12.0% | +39.0 pp | +36.0 pp | +0.70 Noms z-score vs field (1.87); -0.66 Noms share in race (0.47); +0.57 Director nod (1) |
| 8 | Picture – M/C | **The Debut** (The Debut) | 34.0% | 0.0% | 4.0% | +30.0 pp | +34.0 pp | +0.81 Picture missing Dir+SP (0); +0.34 Director nod (1); +0.32 Noms z-score vs field (0.85) |
