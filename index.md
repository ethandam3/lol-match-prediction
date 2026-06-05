# Can a 15-Minute Lead Predict the Winner?
## Forecasting Professional League of Legends Match Outcomes from Early-Game Statistics

**Author:** Ethan Duydam

---

## Introduction

This project investigates competitive League of Legends match data from the 2022 professional season, sourced from [Oracle's Elixir](https://oracleselixir.com/). The dataset tracks every player and team across professional matches worldwide. Each match produces 12 rows — one for each of the 10 players and 2 team-level summaries. For this analysis we work exclusively with the **team-level rows**, leaving us with **25,058 rows and 165 columns** (one row per team per game, covering 12,529 complete matches).

**Central Question:** Can we predict whether a team will win a professional League of Legends match using only statistics available at the 15-minute mark?

This question matters because early leads in professional LoL are frequently cited as decisive, yet it is rarely quantified *how* decisive they actually are. A reliable model answers that question with probability rather than intuition, and sheds light on whether professional play is resilient enough that comebacks remain realistic.

| Column | Description |
|---|---|
| `result` | Match outcome: 1 = win, 0 = loss **(response variable)** |
| `side` | Blue or Red side (determined before the game begins) |
| `gamelength` | Total game duration in seconds |
| `golddiffat15` | Gold difference at 15 min (positive = team is ahead) |
| `xpdiffat15` | XP difference at 15 min |
| `csdiffat15` | Creep-score difference at 15 min |
| `killsat15` | Total kills the team has at 15 min |
| `assistsat15` | Total assists at 15 min |
| `deathsat15` | Total deaths by 15 min |
| `firstdragon` | 1 if team secured first dragon, 0 otherwise |
| `firstherald` | 1 if team secured first Rift Herald, 0 otherwise |
| `firsttower` | 1 if team destroyed first tower, 0 otherwise |
| `firstblood` | 1 if team got first blood, 0 otherwise |
| `league` | Professional league (LCK, LPL, LCS, etc.) |
| `datacompleteness` | `complete` = has full 15-min stats; `partial` = does not |

---

## Data Cleaning and Exploratory Data Analysis

### Data Cleaning

Several columns that are logically boolean (e.g., `result`, `firstdragon`) are stored as floats due to the presence of missing values. We convert them to numeric type explicitly. We also:

- Derived `gamelength_min` (seconds → minutes) for readability.
- Added `side_blue` (1 = Blue, 0 = Red) for numeric comparisons.
- Separated **complete** rows (which have all 15-minute statistics) from **partial** rows (which do not). All 3,776 partial rows are missing every 15-minute stat and are excluded from the prediction model but kept for missingness analysis.

The table below shows the first five rows of the cleaned team-level DataFrame:

| league | side | result | gamelength_min | golddiffat15 | xpdiffat15 | firstdragon | firstherald | firsttower |
|---|---|---|---|---|---|---|---|---|
| LCKC | Blue | 0 | 28.55 | 107.0 | -1617.0 | 0.0 | 1.0 | 1.0 |
| LCKC | Red | 1 | 28.55 | -107.0 | 1617.0 | 1.0 | 0.0 | 0.0 |
| LCKC | Blue | 0 | 35.23 | -1763.0 | -906.0 | 0.0 | 1.0 | 0.0 |
| LCKC | Red | 1 | 35.23 | 1763.0 | 906.0 | 1.0 | 0.0 | 1.0 |
| LCKC | Blue | 1 | 32.87 | 1191.0 | 2298.0 | 1.0 | 0.0 | 0.0 |

### Univariate Analysis

The histogram below shows how game lengths are distributed across all professional matches in the 2022 season.

<iframe src="assets/game_length_dist.html" width="800" height="500" frameborder="0"></iframe>

Game lengths are roughly normally distributed and centered around **31.6 minutes**, with a slight right tail from a small number of unusually long games (>50 min). This tells us that the vast majority of professional games are decided well before the late game, making a 15-minute prediction window reasonable.

The distribution of gold difference at 15 minutes is shown below:

<iframe src="assets/gold_diff_dist.html" width="800" height="500" frameborder="0"></iframe>

The gold difference at 15 minutes is centered at 0 — by construction, one team's advantage equals the opponent's deficit. The spread captures the typical range of early-game variance, with very large gold leads (>7,500) being rare and corresponding to stomps.

### Bivariate Analysis

The box plot below compares the gold difference at 15 minutes between winning and losing teams:

<iframe src="assets/gold_diff_by_result.html" width="800" height="500" frameborder="0"></iframe>

Winning teams hold an average gold lead of roughly **+2,600** at 15 minutes while losing teams average about **-2,600**. The distributions overlap substantially, confirming that a gold lead is predictive but not deterministic — comebacks do happen in professional play, which makes the prediction problem non-trivial.

The grouped bar chart below shows win rates by first objective secured:

<iframe src="assets/win_rate_by_objective.html" width="800" height="500" frameborder="0"></iframe>

Every first objective is associated with a meaningful win rate advantage. **First Tower** shows the strongest signal (~60% win rate), while **First Blood** has the weakest (~53%). These findings motivate including all four objectives as features in our prediction model.

### Interesting Aggregates

The table below shows average per-game statistics grouped by match result, computed over all complete rows:

| Result | kills | deaths | golddiffat15 | xpdiffat15 | firstdragon | firstherald | firsttower | gamelength_min |
|---|---|---|---|---|---|---|---|---|
| Loss | 9.479 | 19.734 | -1725.642 | -1032.84 | 0.423 | 0.417 | 0.317 | 31.7 |
| Win | 19.713 | 9.517 | 1725.642 | 1032.84 | 0.577 | 0.583 | 0.683 | 31.7 |

Winning teams average approximately **2× as many kills** and **half as many deaths** as losing teams. The XP and gold differentials confirm resource advantages compound: winners hold roughly +2,600 gold and +1,200 XP at 15 minutes. Nearly 60% of winning teams secured the first dragon versus ~40% of losing teams.

---

## Assessment of Missingness

### NMAR Analysis

The column **`url`** is likely **Not Missing at Random (NMAR)**. It contains a link to the official match VOD or broadcast. A match lacks a URL when no official video recording exists — which is disproportionately true for lower-tier and regional leagues that receive limited broadcast coverage. Crucially, the matches in those leagues tend to be less notable: played in smaller venues, attracting smaller audiences, and generating less media documentation. The probability of `url` being missing therefore depends on the unobserved "notability" of the match, a property not captured in any column in our dataset.

To make `url` **MAR**, we would need an additional column — such as `league_tier` (Tier 1 / Tier 2 / Challenger) or `avg_viewership` — that fully explains which leagues tend not to produce VOD links.

### Missingness Dependency

The column `golddiffat15` has **3,776 missing values**, all corresponding to rows with `datacompleteness == 'partial'`.

**Test 1 — Missingness of `golddiffat15` depends on `league`**

*Null:* The distribution of `league` is the same for rows where `golddiffat15` is missing and not missing.  
*Alternative:* The distributions differ.  
*Test statistic:* Total Variation Distance (TVD) — appropriate for categorical variables with many categories.  
*Result:* Observed TVD = 0.9926, p-value ≈ 0.000.

We **reject the null**. The missingness of `golddiffat15` depends strongly on `league` — certain leagues (typically smaller regional leagues) disproportionately report partial data.

<iframe src="assets/missingness_tvd.html" width="800" height="500" frameborder="0"></iframe>

The observed TVD falls far to the right of the entire permutation distribution, confirming that this missingness is **MAR on `league`**.

**Test 2 — Missingness of `golddiffat15` does NOT depend on `side`**

*Null:* The proportion of Blue-side rows is the same in the missing and non-missing groups.  
*Alternative:* The proportions differ.  
*Test statistic:* Absolute difference in Blue-side proportion.  
*Result:* Observed |diff| = 0.0000, p-value = 1.000.

We **fail to reject the null**. The missingness of `golddiffat15` is independent of which side a team played on — whether data was recorded has nothing to do with Blue or Red side assignment.

---

## Hypothesis Testing

### Does Blue Side Have a Statistically Significant Win Rate Advantage?

In League of Legends, the **Blue side** is widely believed to hold a structural advantage because Blue side picks first in the draft, allowing them to secure high-priority champions before Red side can. We test whether this advantage is real or attributable to chance.

**Null Hypothesis (H₀):** Blue side and Red side teams win at equal rates. Any observed difference is due to random chance.

**Alternative Hypothesis (H₁):** Blue side teams win at a higher rate than Red side teams.

**Test Statistic:** Blue side win rate − Red side win rate. This is the most natural and interpretable measure of the directional difference between two group proportions. Under H₀ we expect this quantity to be near 0.

**Why a permutation test?** A permutation test makes no distributional assumptions. Under H₀, the side assignment is exchangeable with match outcome — shuffling the outcome labels gives us the null distribution without requiring normality.

**Significance level:** α = 0.05 (one-sided)

**Results:**
- Blue side win rate: **52.48%**
- Red side win rate: **47.52%**
- Observed difference: **+0.0496**
- P-value (one-sided, 1000 permutations): **≈ 0.000**

<iframe src="assets/hypothesis_test.html" width="800" height="500" frameborder="0"></iframe>

The observed win rate difference (~4.9 percentage points) falls entirely outside the null distribution. We **reject H₀** at the 0.05 significance level. The evidence strongly suggests Blue side has a real win rate advantage, consistent with the longstanding belief in the professional community about draft-order benefits. Because this analysis is observational, we note that causality cannot be fully established without controlling for factors such as team strength and meta preferences.

---

## Framing a Prediction Problem

### Prediction Task

**Binary classification:** predict whether a team will **win** (`result = 1`) or **lose** (`result = 0`) a professional match.

**Response variable:** `result` — the match outcome for each team row. We chose this because it directly answers our research question, is available for every row, and has a perfectly balanced class distribution (exactly 12,529 wins and 12,529 losses).

**Evaluation metric:** **Accuracy** — the fraction of teams whose outcome the model correctly predicted. Accuracy is appropriate because the class distribution is perfectly balanced (50/50). There is no class imbalance that would make precision/recall or F1 preferable. An accuracy of 0.75 means the model correctly calls 3 out of 4 games.

### Features Available at Time of Prediction

We imagine a predictor that makes its call **exactly at the 15-minute mark** during a live game. Only information observable at or before that moment is used:

| Feature | Type | Why available at 15 min |
|---|---|---|
| `golddiffat15` | Quantitative continuous | Tracked live |
| `xpdiffat15` | Quantitative continuous | Tracked live |
| `csdiffat15` | Quantitative continuous | Tracked live |
| `kill_diff_at15`* | Quantitative continuous | Derived from kill/death counts at 15 min |
| `obj_score`* | Quantitative discrete | Sum of four binary objective flags; all spawn before 15 min |
| `firstdragon` | Nominal (binary) | Dragon spawns ~5 min |
| `firstherald` | Nominal (binary) | Herald spawns 8 min |
| `firsttower` | Nominal (binary) | First tower typically falls before 15 min |
| `firstblood` | Nominal (binary) | Occurs in the first few minutes |
| `side` | Nominal (binary) | Assigned before the game starts |

*Engineered features introduced in the Final Model step.

Data leakage is avoided by discarding all columns that capture post-15-minute events (total `kills`, `dragons`, `barons`, final `towers`, `result` itself) and by training only on `datacompleteness == 'complete'` rows.

---

## Baseline Model

### Model Description

The baseline uses **Logistic Regression** with **StandardScaler** preprocessing, trained on two features:

| Feature | Type | Encoding |
|---|---|---|
| `golddiffat15` | Quantitative continuous | StandardScaler (zero mean, unit variance) |
| `killsat15` | Quantitative discrete | StandardScaler (zero mean, unit variance) |

- **Quantitative features:** 2
- **Ordinal features:** 0
- **Nominal features:** 0

`StandardScaler` is applied because Logistic Regression is sensitive to feature scale — gold differences are in the thousands while kill counts are in single digits. Scaling puts both features on a common unit. All preprocessing and model training steps are implemented in a single **sklearn Pipeline**.

We split **by `gameid`** rather than by row to ensure that the Blue and Red rows of the same game are never in different splits, which would constitute data leakage.

### Performance

| Split | Accuracy |
|---|---|
| Train | 0.7370 |
| **Test** | **0.7637** |

### Assessment

Predicting correctly ~76% of the time with just two features is a meaningful improvement over the 50% random baseline. However, the model leaves important information unused: XP and CS differentials, first-objective flags, and which side the team played on. The test accuracy closely matches training accuracy, so the model is not overfitting — it is simply underfitting due to limited features. There is room to improve.

---

## Final Model

### Feature Engineering

We engineer **two new features** beyond categorical encodings:

| Engineered Feature | Formula | Rationale |
|---|---|---|
| `kill_diff_at15` | `killsat15 − deathsat15` | Kills alone overcount aggression; subtracting deaths gives the *net combat advantage*. A team with 5 kills and 4 deaths has a much smaller edge than one with 5 kills and 0 deaths. |
| `obj_score` | `firstdragon + firstherald + firsttower + firstblood` | Aggregates all four binary first-objective flags into a single integer (0–4). Securing multiple firsts compounds the advantage beyond any single objective. |

We also include the six raw differential/count features (`golddiffat15`, `xpdiffat15`, `csdiffat15`, plus the three combat stats) and the four individual binary objective flags alongside `obj_score`.

### Transformations

- **`QuantileTransformer(output_distribution='normal')`** on all numeric features: differential columns have heavy tails from occasional stomps; quantile transformation maps each to a standard normal, making splits more informative for tree-based models.
- **`OneHotEncoder(drop='if_binary')`** on `side`: converts Blue/Red to a single 0/1 column.
- Binary objective flags are passed through as-is (already 0/1).

All steps are implemented in a single **sklearn Pipeline** using `ColumnTransformer`.

### Algorithm & Hyperparameter Search

We use a **Random Forest Classifier** and search two hyperparameters using **GridSearchCV with 5-fold cross-validation**:

| Hyperparameter | Values Searched | Justification |
|---|---|---|
| `n_estimators` | [100, 200] | More trees reduce variance; checking 200 vs 100 has low cost |
| `max_depth` | [5, 10, None] | Shallow trees prevent overfitting; deeper trees may capture more complex interactions |

**Best hyperparameters:** `max_depth=5`, `n_estimators=100`  
**Best CV accuracy:** 0.7435

Shallow trees generalized best, consistent with the relatively structured nature of the feature space.

### Improvement Over Baseline

| Model | Test Accuracy |
|---|---|
| Baseline (Logistic Regression, 2 features) | 0.7637 |
| **Final Model (Random Forest, 10 features + 2 engineered)** | **0.7769** |
| Improvement | **+0.0132** |

The final model improves on the baseline by incorporating XP/CS differentials, both engineered features, all four objective flags, and side encoding. `golddiffat15` is by far the most important feature; the engineered `obj_score` ranks higher than most individual objective flags, validating the composite design.

---

## Fairness Analysis

### Group Comparison: Blue Side vs. Red Side

Step 4 established that Blue side wins at a statistically higher rate. A natural follow-up: does our **model** perform equally well on both sides, or is it systematically better at predicting Blue-side outcomes?

**Group X:** Blue side teams  
**Group Y:** Red side teams

**Evaluation metric:** Accuracy — appropriate because both groups are the same size and within each group the win/loss split is near 50/50.

**Null Hypothesis (H₀):** The final model achieves equal accuracy on Blue side and Red side teams. Any observed difference is due to chance.

**Alternative Hypothesis (H₁):** The model's accuracy differs between Blue side and Red side teams.

**Test statistic:** |Accuracy(Blue) − Accuracy(Red)| (absolute difference; two-sided test).

**Significance level:** α = 0.05

**Results:**

| Group | Test Accuracy |
|---|---|
| Blue side | 0.7778 |
| Red side | 0.7760 |
| \|Difference\| | 0.0019 |
| P-value (1000 permutations) | 0.9130 |

<iframe src="assets/fairness_permutation.html" width="800" height="500" frameborder="0"></iframe>

The observed accuracy difference falls well within the null distribution (p = 0.913). We **fail to reject H₀** at the 0.05 significance level. There is no statistically significant difference in model accuracy between Blue and Red side teams. Even though Blue side wins more often in practice, the model's ability to predict those wins is no better than its ability to predict Red side wins — indicating the model is fair with respect to side assignment.
