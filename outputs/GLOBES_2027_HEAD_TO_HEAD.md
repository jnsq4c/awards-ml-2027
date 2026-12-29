# 84th Golden Globes (2027) — Classical ML vs. LLM Swarm (`v1.2.0`) vs. Prediction Markets

- **Ceremony:** 84th Annual Golden Globe Awards (2027-01-10; KPMG ballot lock 2027-01-02)
- **Primary ML Model (selected by out-of-sample CV Log Loss):** `Model 1: Regularized Logistic Regression (Conditional Logit)`
- **Zero-Leakage Firewall:** Trained strictly on 1957–2026 Golden Globes film history, pre-Globes Cannes/Venice/Berlin festivals, **Tier 1** pre-Jan 2 December critics' precursors (NYFCC, LAFCA, NBR winners + Critics' Choice *nominations only*), and **Tier 2** release-locked Wikidata metadata & Rotten Tomatoes scores. Zero BAFTA/Oscar same-season features; zero CCA winners; zero Swarm/Kalshi/Polymarket inputs.
- **Note on Market Quotes:** Raw Kalshi YES prices sum to ~104%–112% per category due to spread/vig (matching `golden-globes-2027-swarm`'s benchmark convention); Polymarket shows `—` where no verified direct quote existed on the Dec 24, 2026 snapshot.

---

## 1. Historical Out-of-Sample Backtest Scorecard

Every ceremony from **2010 to 2026** (17 ceremonies, 119 races) was predicted **strictly out-of-sample** by training only on ceremonies `< Y` (including inner-CV regularization & Softmax temperature tuning).

### Full Modern Window (2010–2026, 119 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (1/N) | 1.6431 | 0.15548 | 0.8062 | 19.4% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4738 | 0.14183 | 0.7353 | 41.5% | 0.0271 |
| Model 1: Regularized Logistic Regression (Conditional Logit) ★ | 1.2723 | 0.12182 | 0.6316 | 51.3% | 0.0182 |
| Model 2: LightGBM (Shallow Trees + Softmax) | 1.2854 | 0.12370 | 0.6413 | 47.1% | 0.0202 |

### Post-HFPA Expanded Electorate Slice (2024–2026, 21 races)

| Model | Race Log Loss (↓) | Nominee Brier (↓) | Race Brier (↓) | Top-1 Accuracy (↑) | ECE (↓) |
|---|---:|---:|---:|---:|---:|
| Model 0A: Uniform (1/N) | 1.7918 | 0.13889 | 0.8333 | 16.7% | 0.0000 |
| Model 0B: Noms-Proportional Heuristic | 1.4902 | 0.12188 | 0.7313 | 45.2% | 0.0699 |
| Model 1: Regularized Logistic Regression (Conditional Logit) ★ | 1.1181 | 0.09585 | 0.5751 | 52.4% | 0.0602 |
| Model 2: LightGBM (Shallow Trees + Softmax) | 1.1812 | 0.09790 | 0.5874 | 52.4% | 0.0513 |

### Calibration Check — Model 1: Regularized Logistic Regression (Conditional Logit) (2010–2026 Out-of-Sample)

| Predicted Win % Bucket | Nominees | Mean Predicted % | Actual Win % | Calibration Gap (Actual − Pred) |
|---|---:|---:|---:|---:|
| 0%–10% | 278 | 4.5% | 6.5% | +2.0 pp |
| 10%–20% | 126 | 14.1% | 11.9% | -2.2 pp |
| 20%–35% | 98 | 27.4% | 27.6% | +0.1 pp |
| 35%–50% | 58 | 41.9% | 39.7% | -2.3 pp |
| 50%–100% | 57 | 65.9% | 63.2% | -2.7 pp |

---

## 2. 2027 Three-Way Alignment Overview

- **Top-1 Leader Agreement (ML vs. Kalshi):** **5 / 7** categories
- **Top-1 Leader Agreement (ML vs. Swarm `v1.2.0`):** **5 / 7** categories
- **Mean Absolute Difference (ML vs. Kalshi raw / vig-free):** 12.24 pp / 11.31 pp
- **Mean Absolute Difference (ML vs. Swarm `v1.2.0`):** 15.25 pp

---

## 3. Category-by-Category 2027 Head-to-Head Forecast

### Picture – Drama

**Leaders:** ML = **Possible Love** (36.2%) | Swarm v1.2.0 = **La bola negra** | Kalshi = **The Odyssey**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Possible Love** | Possible Love | **36.2%** | 36.2% / 34.8% | 0.0% | 4.0% | 6.0% | +36.2 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); +0.34 Won NYFCC/LAFCA/NBR (1); +0.20 Big-3 Critics wins vs field (0.83) |
| **The Odyssey** | The Odyssey | **27.1%** | 27.1% / 35.1% | 47.0% | 54.0% | 42.0% | -26.9 pp (vs Kalshi) | +0.37 CCA nod vs field (0.50); -0.22 Acting noms count (4); +0.21 Runtime vs field (1.08) |
| **La bola negra** | La bola negra | **25.3%** | 25.3% / 15.6% | 53.0% | 47.0% | 42.0% | -27.7 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); +0.12 Picture missing Dir+SP (0); -0.12 RT Tomatometer vs field (-1.65) |
| **All of a Sudden** | All of a Sudden | **7.4%** | 7.4% / 5.3% | 0.0% | 3.0% | 2.0% | +7.4 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.12 Picture missing Dir+SP (0); -0.09 Critics' Choice nod (0) |
| **Fjord** | Fjord | **2.6%** | 2.6% / 4.1% | 0.0% | 1.0% | 6.0% | -3.4 pp (vs Poly) | -0.37 CCA nod vs field (-0.50); -0.25 Picture missing Dir+SP (1); -0.09 Critics' Choice nod (0) |
| **Club Kid** | Club Kid | **1.4%** | 1.4% / 5.2% | 0.0% | 2.0% | 2.0% | +1.4 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.34 Runtime vs field (-1.76); -0.25 Picture missing Dir+SP (1) |

### Picture – M/C

**Leaders:** ML = **The Invite** (29.1%) | Swarm v1.2.0 = **The Invite** | Kalshi = **The Invite**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **The Invite** | The Invite | **29.1%** | 29.1% / 20.0% | 57.0% | 50.0% | 44.0% | -27.9 pp (vs Swarm) | +0.24 CCA nod vs field (0.33); -0.20 Acting noms count (4); +0.18 Picture missing Dir+SP (0) |
| **Project Hail Mary** | Project Hail Mary | **26.4%** | 26.4% / 41.4% | 9.0% | 7.0% | — | +19.4 pp (vs Kalshi) | +0.35 Runtime vs field (1.84); +0.34 Won NYFCC/LAFCA/NBR (1); +0.24 CCA nod vs field (0.33) |
| **Wild Horse Nine** | Wild Horse Nine | **25.5%** | 25.5% / 16.3% | 34.0% | 36.0% | — | -10.5 pp (vs Kalshi) | +0.24 CCA nod vs field (0.33); +0.18 Picture missing Dir+SP (0); +0.17 Fest prize vs rivals (0.83) |
| **The Debut** | The Debut | **10.0%** | 10.0% / 10.3% | 0.0% | 4.0% | — | +10.0 pp (vs Swarm) | -0.49 CCA nod vs field (-0.67); +0.18 Picture missing Dir+SP (0); -0.15 Runtime vs field (-0.79) |
| **I Play Rocky** | I Play Rocky | **5.9%** | 5.9% / 6.4% | 0.0% | 5.0% | — | +5.9 pp (vs Swarm) | +0.24 CCA nod vs field (0.33); -0.18 Picture missing Dir+SP (1); -0.15 Noms z-score vs field (-1.19) |
| **Obsession** | Obsession | **3.0%** | 3.0% / 5.6% | 0.0% | 2.0% | 2.0% | +3.0 pp (vs Swarm) | -0.49 CCA nod vs field (-0.67); -0.18 Picture missing Dir+SP (1); -0.13 Critics' Choice nod (0) |

### Director

**Leaders:** ML = **Christopher Nolan** (33.7%) | Swarm v1.2.0 = **Christopher Nolan** | Kalshi = **Christopher Nolan**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Christopher Nolan** | The Odyssey | **33.7%** | 33.7% / 42.9% | 87.0% | 71.0% | 72.0% | -53.3 pp (vs Swarm) | +0.28 Runtime vs field (1.45); +0.24 CCA nod vs field (0.33); +0.16 Noms z-score vs field (1.27) |
| **Ambrossi & Calvo** | La bola negra | **30.0%** | 30.0% / 23.1% | 13.0% | 24.0% | 25.0% | +17.0 pp (vs Swarm) | +0.24 CCA nod vs field (0.33); +0.19 Runtime vs field (0.99); +0.13 Fest prize vs rivals (0.67) |
| **Martin McDonagh** | Wild Horse Nine | **14.4%** | 14.4% / 9.6% | 0.0% | 3.0% | 10.5% | +14.4 pp (vs Swarm) | +0.24 CCA nod vs field (0.33); +0.13 Fest prize vs rivals (0.67); -0.11 Cannes/Venice/Berlin Comp (1) |
| **Olivia Wilde** | The Invite | **12.5%** | 12.5% / 14.4% | 0.0% | 5.0% | 5.0% | +12.5 pp (vs Swarm) | +0.24 CCA nod vs field (0.33); -0.17 Runtime vs field (-0.87); -0.16 Acting noms count (4) |
| **Jesse Eisenberg** | The Debut | **5.6%** | 5.6% / 4.9% | 0.0% | 2.0% | — | +5.6 pp (vs Swarm) | -0.49 CCA nod vs field (-0.67); -0.18 Runtime vs field (-0.94); +0.14 Overdue veteran (3+ noms, 0 wins) (1) |
| **Alejandro G. Inarritu** | Digger | **3.8%** | 3.8% / 5.1% | 0.0% | 4.0% | 10.0% | -6.2 pp (vs Poly) | -0.49 CCA nod vs field (-0.67); +0.29 Q4 release (Oct–Dec) (1); -0.22 Noms z-score vs field (-1.69) |

### Actor – Drama

**Leaders:** ML = **Matt Damon** (52.8%) | Swarm v1.2.0 = **Andrew Scott** | Kalshi = **Andrew Scott**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Matt Damon** | The Odyssey | **52.8%** | 52.8% / 31.4% | 15.0% | 12.0% | — | +40.8 pp (vs Kalshi) | +0.37 CCA nod vs field (0.50); +0.29 Runtime vs field (1.49); +0.24 Noms z-score vs field (1.87) |
| **John Turturro** | The Only Living Pickpocket In New York | **15.6%** | 15.6% / 29.6% | 4.0% | 9.0% | — | +11.6 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); -0.27 Runtime vs field (-1.42); +0.27 Won NYFCC/LAFCA/NBR (1) |
| **Andrew Scott** | Elsinore | **15.3%** | 15.3% / 22.3% | 81.0% | 78.0% | 82.0% | -66.7 pp (vs Poly) | +0.37 CCA nod vs field (0.50); +0.27 Won NYFCC/LAFCA/NBR (1); +0.16 Big-3 Critics wins vs field (0.67) |
| **Sebastian Stan** | Fjord | **8.9%** | 8.9% / 8.1% | 0.0% | 3.0% | 3.0% | +8.9 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.17 Fest prize vs rivals (0.83); -0.13 Won NYFCC/LAFCA/NBR (0) |
| **Pedro Pascal** | Behemoth! | **5.3%** | 5.3% / 4.8% | 0.0% | 1.0% | — | +5.3 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.29 Q4 release (Oct–Dec) (1); -0.13 Won NYFCC/LAFCA/NBR (0) |
| **Robert Pattinson** | Primetime | **2.1%** | 2.1% / 3.8% | 0.0% | 4.0% | 3.0% | +2.1 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.13 Won NYFCC/LAFCA/NBR (0); -0.13 Runtime vs field (-0.66) |

### Actress – Drama

**Leaders:** ML = **Jeon Do-yeon** (64.7%) | Swarm v1.2.0 = **Jeon Do-yeon** | Kalshi = **Jeon Do-yeon**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Jeon Do-yeon** | Possible Love | **64.7%** | 64.7% / 62.4% | 96.0% | 75.0% | 69.0% | -31.3 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); +0.36 Big-3 Critics wins vs field (1.50); +0.30 Big-3 Critics exact wins (2) |
| **Virginie Efira** | All of a Sudden | **12.0%** | 12.0% / 10.7% | 1.0% | 9.0% | 10.0% | +11.0 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.16 Noms z-score vs field (1.25); +0.15 Noms rank in race (1) |
| **Sandra Huller** | Rose | **11.6%** | 11.6% / 12.4% | 3.0% | 19.0% | 18.0% | +8.6 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); -0.36 Runtime vs field (-1.85); +0.27 Won NYFCC/LAFCA/NBR (1) |
| **Emily Blunt** | Disclosure Day | **5.3%** | 5.3% / 4.9% | 0.0% | 1.5% | — | +5.3 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); +0.14 Overdue veteran (3+ noms, 0 wins) (1); +0.14 Cannes/Venice/Berlin Comp (0) |
| **Renate Reinsve** | Fjord | **4.8%** | 4.8% / 6.5% | 0.0% | 2.0% | 4.0% | +4.8 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.13 Won NYFCC/LAFCA/NBR (0); -0.12 Big-3 Critics wins vs field (-0.50) |
| **Lea Seydoux** | Gentle Monster | **1.6%** | 1.6% / 3.2% | 0.0% | 2.0% | 2.0% | +1.6 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.13 Won NYFCC/LAFCA/NBR (0); -0.13 Fest prize vs rivals (-0.67) |

### Actor – M/C

**Leaders:** ML = **John Malkovich** (55.7%) | Swarm v1.2.0 = **John Malkovich** | Kalshi = **John Malkovich**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **John Malkovich** | Wild Horse Nine | **55.7%** | 55.7% / 54.5% | 98.0% | 88.0% | 86.0% | -42.3 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); +0.34 Won NYFCC/LAFCA/NBR (1); +0.20 Big-3 Critics wins vs field (0.83) |
| **Ryan Gosling** | Project Hail Mary | **16.4%** | 16.4% / 15.6% | 2.0% | 2.0% | — | +14.4 pp (vs Kalshi) | +0.37 CCA nod vs field (0.50); +0.29 Runtime vs field (1.53); -0.12 Q4 release (Oct–Dec) (0) |
| **Seth Rogen** | The Invite | **8.7%** | 8.7% / 11.1% | 0.0% | 2.0% | 2.0% | +8.7 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.25 Runtime vs field (-1.30); +0.22 Noms z-score vs field (1.70) |
| **Anthony Ippolito** | I Play Rocky | **8.0%** | 8.0% / 7.7% | 0.0% | 11.0% | — | +8.0 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); -0.12 Q4 release (Oct–Dec) (0); -0.12 Noms rank in race (5.50) |
| **Yura Borisov** | Artificial | **6.4%** | 6.4% / 5.9% | 0.0% | 1.5% | — | +6.4 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.23 Q4 release (Oct–Dec) (1); +0.13 Runtime vs field (0.66) |
| **Tom Cruise** | Digger | **4.7%** | 4.7% / 5.2% | 0.0% | 3.0% | 3.0% | +4.7 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.23 Q4 release (Oct–Dec) (1); -0.22 RT gap to race leader (-43) |

### Actress – M/C

**Leaders:** ML = **Julianne Moore** (38.3%) | Swarm v1.2.0 = **Julianne Moore** | Kalshi = **Julianne Moore**

| Nominee | Film | ML Model % | (LR / LGBM) | Swarm v1.2.0 % | Kalshi % | Polymarket % | Biggest Disagreement | Top 3 ML Drivers |
|---|---|---:|---|---:|---:|---:|---|---|
| **Julianne Moore** | The Debut | **38.3%** | 38.3% / 28.9% | 78.0% | 88.0% | — | -49.7 pp (vs Kalshi) | +0.37 CCA nod vs field (0.50); -0.15 Runtime vs field (-0.76); +0.13 Noms z-score vs field (1.04) |
| **Olivia Wilde** | The Invite | **30.8%** | 30.8% / 39.7% | 0.0% | 3.0% | — | +30.8 pp (vs Swarm) | +0.37 CCA nod vs field (0.50); -0.22 Acting noms count (4); +0.18 Noms z-score vs field (1.41) |
| **Inde Navarrette** | Obsession | **18.3%** | 18.3% / 14.8% | 22.0% | 14.0% | — | +4.3 pp (vs Kalshi) | +0.37 CCA nod vs field (0.50); +0.12 Runtime vs field (0.64); +0.09 Critics' Choice nod (1) |
| **Hannah Einbinder** | Teenage Sex and Death at Camp Miasma | **5.7%** | 5.7% / 7.8% | 0.0% | 2.0% | — | +5.7 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); +0.33 Runtime vs field (1.69); -0.10 Noms z-score vs field (-0.80) |
| **Olivia Colman** | Wicker | **4.1%** | 4.1% / 5.0% | 0.0% | 1.5% | — | +4.1 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.15 Runtime vs field (-0.76); -0.10 Noms z-score vs field (-0.80) |
| **Zendaya** | The Drama | **2.7%** | 2.7% / 3.7% | 0.0% | 3.0% | 3.0% | +2.7 pp (vs Swarm) | -0.37 CCA nod vs field (-0.50); -0.15 RT Tomatometer vs field (-1.99); -0.15 Runtime vs field (-0.76) |

---

## 4. Largest 2027 Disagreements (ML vs. Swarm `v1.2.0` & Kalshi)

| Rank | Category | Nominee (Film) | ML % | Swarm % | Kalshi % | ML − Kalshi | ML − Swarm | Top ML Drivers |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | Actor – Drama | **Andrew Scott** (Elsinore) | 15.3% | 81.0% | 78.0% | -62.7 pp | -65.7 pp | +0.37 CCA nod vs field (0.50); +0.27 Won NYFCC/LAFCA/NBR (1); +0.16 Big-3 Critics wins vs field (0.67) |
| 2 | Director | **Christopher Nolan** (The Odyssey) | 33.7% | 87.0% | 71.0% | -37.3 pp | -53.3 pp | +0.28 Runtime vs field (1.45); +0.24 CCA nod vs field (0.33); +0.16 Noms z-score vs field (1.27) |
| 3 | Actress – M/C | **Julianne Moore** (The Debut) | 38.3% | 78.0% | 88.0% | -49.7 pp | -39.7 pp | +0.37 CCA nod vs field (0.50); -0.15 Runtime vs field (-0.76); +0.13 Noms z-score vs field (1.04) |
| 4 | Actor – M/C | **John Malkovich** (Wild Horse Nine) | 55.7% | 98.0% | 88.0% | -32.3 pp | -42.3 pp | +0.37 CCA nod vs field (0.50); +0.34 Won NYFCC/LAFCA/NBR (1); +0.20 Big-3 Critics wins vs field (0.83) |
| 5 | Actor – Drama | **Matt Damon** (The Odyssey) | 52.8% | 15.0% | 12.0% | +40.8 pp | +37.8 pp | +0.37 CCA nod vs field (0.50); +0.29 Runtime vs field (1.49); +0.24 Noms z-score vs field (1.87) |
| 6 | Picture – Drama | **Possible Love** (Possible Love) | 36.2% | 0.0% | 4.0% | +32.2 pp | +36.2 pp | +0.37 CCA nod vs field (0.50); +0.34 Won NYFCC/LAFCA/NBR (1); +0.20 Big-3 Critics wins vs field (0.83) |
| 7 | Actress – Drama | **Jeon Do-yeon** (Possible Love) | 64.7% | 96.0% | 75.0% | -10.3 pp | -31.3 pp | +0.37 CCA nod vs field (0.50); +0.36 Big-3 Critics wins vs field (1.50); +0.30 Big-3 Critics exact wins (2) |
| 8 | Actress – M/C | **Olivia Wilde** (The Invite) | 30.8% | 0.0% | 3.0% | +27.8 pp | +30.8 pp | +0.37 CCA nod vs field (0.50); -0.22 Acting noms count (4); +0.18 Noms z-score vs field (1.41) |
