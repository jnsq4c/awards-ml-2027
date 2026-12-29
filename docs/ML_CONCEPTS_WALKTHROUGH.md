# Practical ML Concepts Walkthrough — Learning Through `awards-ml-2027`

*Written for software engineers learning classical tabular machine learning from scratch. Every concept below is tied directly to real code and real numbers from our 84th Golden Globes (2027) pipeline.*

---

## 1. What Problem Are We Actually Solving?

At the Golden Globes, each category (e.g., *Best Motion Picture – Drama*) has **5 or 6 nominees**, and **exactly one wins** (setting aside five rare historical ties since 1957).

That means this is **not** an ordinary "predict Yes/No independently for each row" problem. It is a **group-level choice problem** (also called *discrete choice* or *horse-race modeling*):
- Winning depends on **who you are running against** in that exact race. A film with 5 nominations is a runaway favorite in a year where rivals have 2–3 nominations, and an underdog in a year where a rival has 9.
- The predicted win probabilities inside each race **must sum to 100.0%**.

Our dataset (`fluzao/film-awards-db`, filtered to `scope == "main"`) gives us **2,614 nominee rows across 502 races** spanning **1957–2027** (495 completed historical races + 7 unannounced 2027 races), plus **1944–1956** winners for computing historical career priors. In ML terms, ~2,500 rows is a **small, high-noise tabular dataset**. That single fact drives almost every good engineering decision in this repo.

---

## 2. Why Time-Split Validation Matters (Zero Data Leakage)

### The Trap: Random Train/Test Splits
Most beginner ML tutorials call `train_test_split(X, y, test_size=0.2, random_state=42)` or random 5-fold CV. On time-ordered data like awards ceremonies, **random splits silently cheat**:
- A model trained on 2024–2026 ceremonies while "testing" on 2018 already knows future electorate shifts (like the post-2023 expanded international voting body) and future career trajectories.
- Your validation score looks artificially great, and then the model falls apart on Jan 10, 2027.

### Our Solution: Expanding-Window Time-Series CV (`src/eval/backtest.py`)
For every test ceremony year $Y \in \{2010, 2011, \dots, 2026\}$ (17 ceremonies × 7 categories = **119 out-of-sample races**):
1. We train **strictly** on ceremonies `< Y` (e.g., to predict 2015, we train only on 1957–2014).
2. Even **hyperparameter tuning** (choosing regularization strength `C` and Softmax temperature `T`) happens strictly *inside* `< Y` using an inner expanding window of the 12 years immediately before `Y`.
3. We never touch year `Y`'s winners—and `tests/test_no_leakage.py` proves this by flipping 2026's labels and asserting that 2026's predictions do not change by even $10^{-12}$.

### Point-in-Time Feature Discipline (The Firewall)
Every feature must be genuinely observable **before the Jan 2, 2027 KPMG ballot lock**:
- **Allowed:** Same-year Golden Globe *nominations* (announced in December), historical Golden Globe nominations/wins strictly `< Y`, and pre-Globes major film festivals (**Cannes** in May, **Venice** in September, **Berlin** in February) strictly `< Y`.
- **Forbidden:** Same-season **BAFTA** or **Oscar** results (they happen *after* the Globes), same-year Golden Globe `result == "won"`, and **Swarm / Kalshi / Polymarket** probabilities (those are post-prediction benchmarks only!).

---

## 3. Proper Scoring Rules: What Brier Score & Log Loss Actually Penalize

Why don't we judge models by **Top-1 Accuracy** alone?

Suppose two models both pick the right winner in Best Picture:
- Model A says **55%** on the winner.
- Model B says **95%** on the winner—and in another category where an upset happens, Model B says **0.1%** on the actual winner while Model A says **15%**.

Top-1 accuracy treats Model A and Model B identically (1/2 = 50% each). In reality, if you are calibrating probabilities against prediction markets (Kalshi/Polymarket) or an LLM voter swarm, **how confident you were when you were right—and how badly you missed when you were wrong—matters enormously**.

### Log Loss (Race Cross-Entropy)
For a race where the true winner received predicted probability $p_{\text{winner}}$, the Race Log Loss is:

$$\text{LogLoss}_{\text{race}} = -\ln(p_{\text{winner}})$$

- Predicting $p = 1.00$ on the winner gives $0.00$ penalty.
- Guessing uniformly among 5 nominees ($p = 0.20$) gives $-\ln(0.20) = 1.6094$; among 6 nominees ($p = 0.167$) gives $-\ln(1/6) = 1.7918$.
- **Crucial property:** Log Loss punishes **confident misses exponentially**. Giving an actual winner $1\%$ costs $-\ln(0.01) = 4.61$ (nearly 3× worse than guessing uniformly!), and giving an actual winner $0\%$ costs $+\infty$!
- That's why our **Model 1** (`1.3913` in 2010–2026; `1.2909` in 2024–2026) beats Uniform (`1.6431` / `1.7918`) and the Noms-Proportional heuristic (`1.4738` / `1.4902`) so decisively.

### Brier Score
Nominee-level Brier Score is simply Mean Squared Error on probabilities:

$$\text{Brier} = \frac{1}{N_{\text{rows}}} \sum_{i} (p_i - y_i)^2 \quad \text{where } y_i \in \{0, 1\}$$

- Lower is better (`0.0` = clairvoyant).
- Unlike Log Loss, Brier Score has a bounded maximum penalty ($1.0$) for a confident miss, so it rewards overall squared-error accuracy across *all* nominees (winners and losers alike) without blowing up on one shock upset.
- In our 2010–2026 backtest, **Model 1** achieves the lowest Nominee Brier (`0.13627` vs. Uniform `0.15548`, Heuristic `0.14183`, LightGBM `0.13898`).

### Calibration Check (When the Model Says 60%, Does It Win 60% of the Time?)
A model is **well-calibrated** if events it assigns $p\%$ probability actually occur about $p\%$ of the time. Here is our **Model 1** out-of-sample calibration across all 617 nominees in 2010–2026:

| Predicted Win % Bucket | Nominees | Mean Predicted % | Actual Win % | Gap (Actual − Pred) |
|---|---:|---:|---:|---:|
| 0%–10% | 161 | 6.4% | 4.3% | -2.0 pp |
| 10%–20% | 229 | 14.6% | 13.5% | -1.1 pp |
| 20%–35% | 146 | 26.2% | 31.5% | +5.3 pp |
| 35%–50% | 58 | 41.0% | 36.2% | -4.8 pp |
| 50%–100% | 23 | 57.4% | 60.9% | +3.5 pp |

Look at that monotonicity: as Model 1's predicted probability rises from `6.4%` → `14.6%` → `26.2%` → `41.0%` → `57.4%`, the actual historical win rate rises cleanly right alongside it (`4.3%` → `13.5%` → `31.5%` → `36.2%` → `60.9%`), with an Expected Calibration Error (ECE) of just **2.77 percentage points**!

---

## 4. Per-Race Softmax & Conditional Logit (`src/models/logistic.py`)

### Why Not Ordinary Binary Logistic Regression?
If you train a standard binary classifier on each nominee independently, the 6 nominees in Best Director might get raw probabilities `[0.42, 0.31, 0.25, 0.18, 0.12, 0.08]`, summing to `136%`.

Instead, **Conditional Logit** (McFadden's discrete-choice model) assigns every nominee $i$ in race $r$ a linear score:

$$s_i = w_1 x_{i,1} + w_2 x_{i,2} + \dots + w_p x_{i,p}$$

and applies **Softmax within race $r$** with temperature $T > 0$:

$$P(i \text{ wins race } r) = \frac{\exp(s_i / T)}{\sum_{j \in r} \exp(s_j / T)}$$

Three elegant consequences for software engineers:
1. **Guaranteed 100% race sum:** Every category's probabilities sum to `1.0000` by construction.
2. **Temperature $T$ is a single calibration knob:**
   - $T > 1$ softens scores (pushes probabilities toward $1/N$, fixing overconfidence).
   - $T < 1$ sharpens scores (pushes the leader higher, fixing underconfidence).
   - Because $T$ is just **1 scalar** tuned on inner out-of-fold predictions, it barely risks overfitting. For our final 2027 models: Model 1 tuned to `T = 1.004` (already naturally calibrated!), while LightGBM tuned to `T = 1.138` (meaning LightGBM's raw tree margins were slightly overconfident and needed ~14% softening!).
3. **Why constant-per-race features cancel out inside Softmax:** Notice that if you add a constant $c$ to every nominee's score in race $r$, $\exp((s_i + c)/T) / \sum_j \exp((s_j + c)/T) = \exp(s_i/T) / \sum_j \exp(s_j/T)$—it cancels completely! That's why race-level flags like `is_post_hfpa_era` only move Softmax probabilities when **interacted** with nominee-varying features (e.g., `post_hfpa_x_non_english`) or inside tree splits in LightGBM.

---

## 5. Regularization, Feature Scaling, and a Real Bug We Caught

### Why Regularization Stops Overfitting on Small Datasets
With 33 features and ~480 training races, an unregularized model can memorize quirky coincidences from the 1970s or 1990s by assigning huge weights ($w = \pm 5.0$). **L2 regularization** adds a penalty $\frac{1}{2 C \cdot n_{\text{races}}} \sum_j w_j^2$ to the loss function:
- Think of L2 as a **tax on large weights**. A feature must consistently predict winners across *many* races to justify a large weight.
- Smaller `C` = heavier tax (stronger shrinkage toward 0). Larger `C` = lighter tax.

### Real Practical ML Lesson: Why Naive `StandardScaler` Broke L2 on Rare Flags
During development, we ran an ablation that every engineer learning ML should see:
- Initially, we applied sklearn's `StandardScaler` (divide every column by its standard deviation `std`) to all 33 features.
- For a **rare binary 0/1 flag** (like `post_hfpa_x_non_english`, which is `1` in only ~0.4% of historical rows, so `std ≈ 0.06`), dividing by `std` turned a `0 → 1` toggle into a **`+16 sigma` jump**!
- Because L2 penalizes $w_{\text{std}}^2$, inflating $x$ by 16× made the L2 tax **256× weaker** on rare binary flags than on common features—letting just 3 years of post-HFPA data swing 2027 predictions wildly!
- **The Fix (`GelmanScaler`):** Following Andrew Gelman (2008), we scale continuous/count features by `2 * std` and keep binary `0/1` features at scale `1.0` (mean-centered only).
- **The Result (strictly on historical 2010–2026 CV, zero 2027 peeking):**
  - 2010–2026 Race Log Loss improved from `1.4008` → **`1.3913`**
  - 2024–2026 Post-HFPA Race Log Loss plummeted from `1.3525` → **`1.2909`** (`-0.0616` nats!)
  - Final inner-CV hyperparameters stabilized cleanly at `C = 1.0, T = 1.004`.

---

## 6. Why Logistic Regression Beat LightGBM (Honest Bias-Variance Lesson)

| Model | 2010–2026 Log Loss (↓) | 2010–2026 Brier (↓) | 2024–2026 Log Loss (↓) | 2024–2026 Brier (↓) |
|---|---:|---:|---:|---:|
| Model 0A: Uniform (1/N) | 1.6431 | 0.15548 | 1.7918 | 0.13889 |
| Model 0B: Noms-Proportional Heuristic | 1.4738 | 0.14183 | 1.4902 | 0.12188 |
| **Model 1: Regularized Conditional Logit** | **1.3913** | **0.13627** | **1.2909** | **0.11621** |
| Model 2: Conservative LightGBM | 1.4336 | 0.13898 | 1.3838 | 0.11707 |

Even with very conservative LightGBM settings (`max_depth=3`, `num_leaves=7`, `min_child_samples=35`, `reg_lambda=5.0`), **Model 1 beat LightGBM out-of-sample on both windows**. Why?
1. **Exact Loss Alignment:** Model 1 directly optimizes within-race Softmax cross-entropy, whereas LightGBM trains trees against independent binary log-loss and only applies per-race Softmax afterward.
2. **Small-N Variance:** Tree models partition data into rectangular boxes. With only ~480 historical winners total, splitting the data even 3 levels deep leaves tiny, noisy leaf buckets. A smooth, regularized linear model shares statistical strength across all 480 races cleanly.

**Engineering takeaway:** Never force a more complex model when a simpler, more interpretable model beats it out-of-sample!

---

## 7. Exact Top Weights & Feature Importances Our Models Learned

### Model 1 (Conditional Logit — Final 1957–2026 Fit, `C = 1.0`, `T = 1.004`)
Because we use `GelmanScaler`, each weight is the **exact log-odds shift** for toggling a binary flag (`0 → 1`) or shifting a continuous feature by `2 standard deviations`:

| Rank | Feature | Scale | Weight | Plain-English Meaning |
|---:|---|---|---:|---|
| 1 | `picture_x_missing_dir_and_sp` | binary (0→1) | **-1.624** | **Huge structural ceiling:** Best Picture nominees missing *both* Director and Screenplay suffer a massive `-1.62` log-odds penalty (~80% drop in odds). |
| 2 | `fest_acting_prize_won` | binary (0→1) | **+0.932** | Winning Cannes Best Actor/Actress, Venice Volpi Cup, or Berlin Silver Bear strongly predicts a Golden Globe acting win. |
| 3 | `fest_major_jury_prize_won` | binary (0→1) | **-0.830** | Historically, films winning a festival *runner-up* jury prize (Grand Prix / Grand Jury Prize) underperform their nomination count at the Globes. |
| 4 | `film_is_non_english_nod` | binary (0→1) | **+0.779** | Non-English films that cross over into top core categories historically punch above raw nomination count (partially offset by `-0.580` in `post_hfpa_x_non_english` as more non-English films now split votes against each other!). |
| 5 | `film_has_director_nod` | binary (0→1) | **+0.681** | Having a Best Director nomination is one of the strongest universal signals of broad voter enthusiasm across Picture and Acting. |
| 6 | `film_noms_race_zscore` | continuous (2 SD) | **+0.674** | Relative nomination advantage over *this specific category's rivals* matters far more than raw nomination count alone. |
| 7 | `fest_director_prize_won` | binary (0→1) | **+0.564** | Winning Best Director at Cannes, Venice, or Berlin carries strong predictive lift. |
| 8 | `acting_x_has_picture_nod` | binary (0→1) | **+0.430** | Acting nominees whose film also earned a Best Picture nod win at meaningfully higher rates than lone-nomination performances. |
| 9 | `person_double_nom_flag` | binary (0→1) | **-0.378** | **Vote-splitting / parking drag:** People nominated twice in the same ceremony have lower win odds per individual category. |
| 10 | `is_overdue_veteran` | binary (0→1) | **+0.349** | Nominees with 3+ prior GG film nominations and 0 wins earn a real historical "overdue" lift. |

### Model 2 (LightGBM — Top Gain Shares)
LightGBM concentrated over 65% of its total split gain on **relative nomination strength**:
1. `film_noms_race_zscore` (`31.4%` gain)
2. `film_noms_race_share` (`27.4%` gain)
3. `film_noms_minus_race_max` (`7.2%` gain)
4. `acting_x_has_picture_nod` (`5.1%` gain)
5. `film_has_picture_nod_vs_race_avg` (`4.7%` gain)

---

## 8. What the 2027 Disagreements Teach Us About Tabular ML vs. LLM Swarms & Markets

Comparing `outputs/GLOBES_2027_HEAD_TO_HEAD.md` against `Swarm v1.2.0` and `Kalshi` reveals **exact, instructive boundaries** between structural tabular ML and qualitative/precursor-rich forecasters:

1. **Where Classical ML Shines (Structural Calibration):**
   - In **Picture – M/C**, **Actor – M/C**, and **Actress – M/C**, Model 1 agrees on the exact #1 favorite with both Swarm and Kalshi (**The Invite**, **John Malkovich**, **Julianne Moore**), while keeping calibrated probabilities (`35.5%–51.8%`) rather than extreme `96%–98%` certainty.
   - In **Picture – Drama**, Model 1 independently agrees with Swarm `v1.2.0` in favoring **La bola negra** (`63.5%` ML, `53.0%` Swarm) over Kalshi favorite **The Odyssey** (`21.4%` ML, `54.0%` Kalshi), driven by *La bola negra*'s Cannes Best Director win + Screenplay nod vs. *The Odyssey*'s Screenplay snub.
   - Model 1 independently rediscovered and enforced the structural ceiling on Picture nominees missing Director & Screenplay (`Fjord` `1.4%`, `Club Kid` `0.8%`, `Project Hail Mary` `1.8%`, `Obsession` `1.8%`, `I Play Rocky` `1.3%`).
2. **Where Classical ML Has Explicit Blind Spots (Missing Features, Not Broken Math):**
   - **Actress – Drama (Jeon Do-yeon `7.9%` ML vs. `96%` Swarm / `75%` Kalshi):** `film-awards-db` contains zero December US critics awards (NYFCC, LAFCA, NBR, Blue Dragon)—which Jeon Do-yeon swept. Because ML only sees Cannes/Venice/Berlin + GG nominations, it boosts Cannes Best Actress winner **Virginie Efira** (`56.7%`) instead.
   - **Actor – Drama (Andrew Scott `6.9%` ML vs. `81%` Swarm / `78%` Kalshi):** `Elsinore` has only 1 Golden Globe nomination total, whereas `The Odyssey` has 9. Without critics' precursor wins or review scores, tabular ML follows historical Best-Picture coattails to **Matt Damon** (`51.0%`).
   - **Director (Christopher Nolan `16.4%` ML vs. `87%` Swarm / `71%` Kalshi):** Historically our hardest category for nomination-only ML (`17.6%` Top-1, `1.614` Log Loss). ML penalizes Nolan for missing Screenplay + double nomination (`Original Song`) + ensemble-heavy acting nods, while rewarding Ambrossi & Calvo's Cannes Best Director win (`39.4%`).

**Bottom line for the Jan 10, 2027 three-way test:** Every single disagreement is traceable to a concrete, inspectable feature—and sets up a super clean Q1 roadmap!

---

## 9. Update: What Happened When We Added Tier 1 & Tier 2 Data (Feature Ablation)

To verify that new data genuinely improves out-of-sample predictions (rather than overfitting), we ran a strict expanding-window CV ablation on **2010–2026** before ever looking at 2027:

| Feature Set | 2010–2026 Log Loss (↓) | 2010–2026 Brier (↓) | 2010–2026 Top-1 (↑) | 2010–2026 ECE (↓) | 2024–2026 Log Loss (↓) | 2024–2026 Top-1 (↑) |
|---|---:|---:|---:|---:|---:|---:|
| Base (33 feats) | 1.3912 | 0.13625 | 42.0% | 0.0277 | 1.2907 | 38.1% |
| + Tier 1 December Critics (42 feats) | 1.3034 | 0.12542 | 49.6% | 0.0215 | 1.1730 | 52.4% |
| + Tier 2 Wikidata Metadata & RT (40 feats) | 1.3756 | 0.13352 | 42.0% | 0.0120 | 1.2720 | 42.9% |
| **Base + Tier 1 + Tier 2 (49 feats)** | **1.2723** | **0.12182** | **51.3%** | **0.0182** | **1.1181** | **52.4%** |

### Key Learning Takeaways from the Ablation
1. **Tier 1 (NYFCC, LAFCA, NBR winners + Critics' Choice *nominations only*)** was the single biggest jump (`-0.088` Log Loss, `+7.6 pp` Top-1). Why? Critics' wins directly measure *critical consensus on a specific performance or film*—which raw nomination counts miss.
2. **Tier 2 (Wikidata release month, runtime, language, country, distributor, Rotten Tomatoes Tomatometer)** added an independent lift (`-0.016` Log Loss alone, `-0.031` when combined with Tier 1) and tightened calibration (`ECE = 1.82 pp` across 617 nominees; `20–35%` bucket averages `27.4%` predicted vs `27.6%` actual!).
3. **Top Learned Weights (`C = 0.05`, `T = 1.160`):**
   - `#1` `critics_big3_any_exact_win` (`+0.469`)
   - `#2` `cca_nom_vs_race_avg` (`+0.432`)
   - `#3` `picture_x_missing_dir_and_sp` (`-0.427`)
   - `#4` `is_q4_release` (`+0.406`)
   - `#5` `film_duration_zscore_race` (`+0.402`)
4. **Effect on 2027 (zero market/swarm peeking):** Top-1 leader agreement rose to **5 / 7** with both Kalshi and Swarm `v1.2.0`—Model 1 now independently picks **Jeon Do-yeon** (`64.7%`, Actress – Drama) and **Christopher Nolan** (`33.7%`, Director), alongside **The Invite** (`Picture – M/C`), **John Malkovich** (`Actor – M/C`), and **Julianne Moore** (`Actress – M/C`). The two remaining contrarian calls (**Possible Love** in Picture – Drama at `36.2%` via LAFCA Best Film + CCA nod, and **Matt Damon** in Actor – Drama at `52.8%` via 9-nom coattails + runtime vs. Andrew Scott's 1-nom `Elsinore`) are crystal-clear tests for Jan 10, 2027!

