# Predicting 1,000-Yard NFL Rushing Seasons

A classification model that estimates, **before a season starts**, whether a running back will rush for 1,000+ yards — built to help an NFL front office price contract incentives.

Graduate coursework, Machine Learning for Business (BYGB 7967), Fordham University Gabelli School of Business, Fall 2026.

---

## The problem

Under the NFL's collective bargaining agreement, a performance incentive is classified as **Likely To Be Earned** (LTBE) or **Not Likely To Be Earned** (NLTBE), and that classification determines whether the money counts against this year's salary cap. The league's rule for making the call is a single binary: *did the player hit the benchmark last season?*

That rule is fine as accounting. It is weak as a forecast — it treats a back who gained 1,900 yards and a back who gained 1,010 as identical, and it writes off everyone below the line entirely. The question here is whether a model can do better, and what that's worth.

## The constraint that shaped everything

The front office decides in March. So **every predictor has to be knowable before Week 1.**

This rules out the strongest signal available. The best predictor of a back's rushing yards in a season is how many carries he gets *that* season — but carries are the consequence of decisions not yet made. Including them would produce an excellent model that cannot be used.

Every feature therefore comes from the prior season (yards, games, carries, targets, receptions) or is fixed before kickoff (age, draft position, height, weight, years of experience, era).

## Data

**1,438 player-seasons covering 428 running backs, 2005–2024**, assembled from three [nflverse](https://github.com/nflverse/nflverse-data) sources: seasonal player stats, draft picks, and rosters. `src/build_rb_dataset.py` reproduces the raw file from scratch.

The dependent variable `hit_1000` is 1 if the back rushed for 1,000+ yards that season. 236 of 1,438 did — a 16.4% base rate.

The raw file carries 35 columns; the modeling file carries **21 predictors**. The trail from one to the other is in `01_data_preprocessing.ipynb`: identifiers removed, same-season outcome variables removed as leakage, derived rate statistics excluded, draft round dummy-coded, and one dummy (`round_8`) dropped because it flagged exactly the same 253 rows as the existing `undrafted` flag.

---

## The finding that mattered most

**The standard random train/test split leaks, badly.**

1,438 rows come from only 428 players, so a random split scatters the same player's consecutive seasons across both sides. Under `train_test_split(random_state=1)`, **246 of 288 test rows shared a player with the training set.** The model wasn't learning what makes a back reach 1,000 yards — it was recognizing Frank Gore.

The cost: **AUC inflated by 0.0215.** Random cross-validation folds inside the training set repeat the same mistake, reporting 0.8304 where the honest figure is 0.8196.

The fix is a **temporal partition** — train on 2005–2020, test on 2021–2024 — with chronologically ordered CV folds that always train on the past and validate on the future. This also matches how the model would actually be used.

## Model selection

Five techniques were fitted. The comparison is on the held-out 2021–2024 seasons.

| Technique | CV ROC-AUC | Test AUC | Outcome |
|---|---|---|---|
| **LASSO logistic** | 0.8196 | **0.8113** | **Selected** |
| Neural network (MLP) | 0.8206 | 0.8129 | Rejected |
| k-nearest neighbours | 0.8047 | 0.8056 | Rejected |
| Logistic regression | — | 0.8041 | Retained as baseline |
| Classification tree (depth 3) | — | 0.7930 | Retained for its rules |
| League LTBE rule | — | 0.6559 | Benchmark |

**The neural network scored higher and was rejected anyway.** It beat LASSO by 0.0010 on cross-validation and 0.0016 on test. With 45 positive cases in the test set, the standard error on AUC is near 0.06 — the gap is roughly a thirtieth of it. Performance cannot distinguish these two models.

When two models tie, the tiebreaker should be something that matters. Here that's explainability: the client is a front office that has to justify a number to a player's agent. LASSO returns a coefficient per predictor and uses 10 of 21; the network returns neither coefficients nor rules.

## Accuracy is the wrong metric here

At the default 0.5 threshold the selected model identifies **1 of 45** backs who actually reached 1,000 yards. That looks broken until you check the alternative: **predicting "no" for every back scores 85.8% accuracy** — higher than any fitted model, because only 14.2% of test seasons are positive.

So the threshold comes from the economics instead. Reserving cap space pays off `B` when the back hits and costs `C` when he doesn't; not reserving is the zero baseline:

```
p·B − (1 − p)·C > 0   ⟹   p > C / (B + C)
```

With B = $500,000 (NFL Football Operations' own published incentive example) and C = $100,000 (our assumption — roughly a year's opportunity cost on the cap space, since an unearned LTBE incentive is credited back the following season):

**p\* = 100,000 / 600,000 = 0.1667**

A sweep across candidate thresholds on the *training* partition independently returned 0.17.

## Results

Simulated planning value per player-season across the 317 held-out seasons:

| Decision rule | Value / player-season | Correct | Unnecessary |
|---|---|---|---|
| Reserve for no one | $0 | 0 | 0 |
| League LTBE rule | $20,820 | 18 | 24 |
| LASSO model alone | $21,136 | 21 | 38 |
| **Hybrid rule** | **$26,498** | 25 | 41 |

The model used alone beats the league's rule by only $316 despite a large AUC gap — it wins where the rule is blind and loses where the rule already works. Among the 275 backs the rule classifies NLTBE it reserves for none and earns $0, while the model earns $6,545. Among the 42 it classifies LTBE, the rule earns $157,143 against the model's $116,667.

The **hybrid rule** keeps the league's classification for backs who already cleared 1,000 yards and applies the model only to the group the rule writes off: **+27.3% over the benchmark.** Because it reserves for everyone the rule reserves for plus a shrinking extra group, it cannot fall below the league's rule at any cost assumption — and its advantage stays positive up to a false-positive cost of 44% of the incentive. The model used alone has no such floor and goes negative above 20.5%.

### What the model says about the league's own variable

LASSO ranks predictors by the largest penalty at which each coefficient survives:

| Rank | Predictor | α |
|---|---|---|
| 1 | Prior rushing yards | 120.00 (never eliminated) |
| 2 | Draft position | 54.14 |
| 3 | Age | 39.37 |
| … | | |
| **12** | **Prior 1,000-yard status** | **2.24** |

`prev_hit_1000` — the only variable the league's rule uses — ranks **12th of 21**, and is one of the 11 predictors zeroed out of the final model. The binary discards magnitude; the continuous measure dominates the threshold version of itself.

One coefficient is worth flagging: `prev_games` is **negative**. Holding prior rushing yards constant, a back who needed more games to reach that yardage is *less* likely to repeat — the variable acts as an efficiency measure. The classification tree found the same relationship independently, splitting on prior games at 12.5.

---

## Limitations

- **The model cannot see injuries**, which is its largest single source of error. Of the four backs rated above 0.50 in the test window, three fell short — and all four missed significant playing time. Derrick Henry in 2021 was rated 79.0% and finished with 937 yards in 8 games, a pace above 2,000.
- **Dollar figures are simulated planning value, not savings.** The $500,000 is the league's published example; the $100,000 is an assumption.
- **LASSO path ranking is predictive contribution, not causal importance.**
- **Probabilities are not calibrated.** They are used for ranking and for a cost-derived threshold, not as literal likelihoods.
- **Era drift is real.** `season_index` carries a negative coefficient: later seasons are harder, consistent with the league-wide shift toward committee backfields.

## What's in here

```
notebooks/
  01_data_preprocessing.ipynb    Parts 1–8: assembly → imputation → dummy coding → standardization
  02_predictive_modeling.ipynb   Parts 9–16: partition → logistic → LASSO → tree → decision analysis
  03_rejected_approaches.ipynb   R1–R6: six approaches tried and discarded, with reasons
src/
  build_rb_dataset.py            Rebuilds the raw dataset from nflverse releases
data/
  rb_1000_dataset.csv            Raw assembled file (1,438 × 35)
  rb_1000_cleaned.csv            Standardized — for the penalized models
  rb_1000_cleaned_unscaled.csv   Original units — for the tree, so splits read in yards
  player_info.csv                Identifiers, keyed on observation_id
  scaling_stats.csv              Training means and standard deviations
```

**`03_rejected_approaches.ipynb` is the one to open if you only open one.** It documents the six dead ends — the random partition, derived rate statistics, the depth-2 tree, the 0.5 threshold, kNN and the neural network, and random CV folds — each with the reason it was dropped. Most of the judgment in this project lives there rather than in the path that worked.

### Running it

```bash
pip install -r requirements.txt
cd notebooks && cp ../data/*.csv .    # notebooks were written for Colab, where files sit in the working directory
jupyter lab
```

Two cleaned datasets exist deliberately: the penalized models need standardized predictors because the penalty applies to coefficient magnitudes, while the tree uses original units so its splits read as `prev_rushing_yards > 1334` rather than `> 0.43`.

---

## Credits

Team project for BYGB 7967 — **Casey Oiki, Yutaka Ozeki, Carlo Reyes, Perry Krosser.** Published with the team's permission.

I ([@careyes05](https://github.com/careyes05)) owned the data preprocessing and modeling pipelines, the implementation write-up, and the predictor-importance analysis.

Data from [nflverse](https://github.com/nflverse/nflverse-data). Incentive classification rules per the [NFL CBA](https://nflpa.com/cba) and [NFL Football Operations](https://operations.nfl.com/).
