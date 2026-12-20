# PROMPT_LOG — Group IF5 (Boris Danailov, Ahmed Ben Rejeb)

AI tool used: Claude (Anthropic), as an engineering accelerator. Each entry documents a high-stakes decision: the bare prompt we started with (v1), why it failed, the constrained prompt we used instead (v2) and how the output was verified. Every constrained prompt states the **data schema**, the **leakage boundary**, the **statistical assumptions to check** and a **fallback**. Flaws caught in the outputs are listed in `AI_AUDIT.md`.

| # | Decision | Owner | Week |
|---|---|---|---|
| 1 | Leakage boundary: snapshots before kick-off, no in-match statistics | Boris Danailov | 1–2 |
| 2 | Point-in-time Elo ratings | Boris Danailov | 2 |
| 3 | Statistical test selection and metric choice | Ahmed Ben Rejeb | 2 |
| 4 | Hyperparameter tuning, ensembles and MLP on 192 matches | Boris Danailov | 3 |
| 5 | Paired bootstrap comparison with the bookmaker | Ahmed Ben Rejeb | 3 |
| 6 | Final report: claims, uncertainty and failure modes | Boris Danailov | 4 |

---

## Entry 1 — Leakage boundary for odds features (Owner: Boris Danailov, Weeks 1–2)

**Bare prompt (v1):** "I have a CSV of Winamax odds snapshots for Premier League matches. Build features to predict the result of each match: odds movement, volatility and team statistics."

**Problem with v1:** the output used shots, corners and goals of the predicted match (`HS`, `AS`, `HC`, `FTHG`…) as inputs, aggregated *all* snapshots including in-play ones, and treated each snapshot as an independent observation.

**Constrained prompt (v2):**
```
Schema: dataset_final_epure.csv, one row per snapshot. Columns: source_file (Unix
timestamp in the name, UTC), Date (dd/mm/yyyy), Time (UK local kick-off), HomeTeam,
AwayTeam, cote_1, cote_N, cote_2 (decimal odds), match stats FTHG..AR, target FTR in {H,D,A}.
Task (pandas only):
1. snapshot_utc = pd.to_datetime(source_file timestamp, unit="s").
2. kickoff_utc = (Date + Time).tz_localize("Europe/London").tz_convert("UTC").tz_localize(None).
3. Keep rows with snapshot_utc < kickoff_utc; print how many rows are dropped and
   assert that 0 remaining rows have snapshot_utc >= kickoff_utc.
4. Group by (Date, HomeTeam, AwayTeam) -> ONE row per match: first/last odds, last-first
   change, std of each odds series (volatility), number of changes, normalised implied
   probabilities q_k = (1/o_k) / sum_j(1/o_j) and margin = sum_j(1/o_j) - 1.
Leakage boundary: never use FTHG, FTAG, HS, AS, HST, AST, HF, AF, HC, AC, HY, AY, HR, AR
of the predicted match as features; they are known only after the final whistle.
Checks: print the number of snapshots removed by the filter, the number of snapshots
per match and the share of snapshots where any odds value changes.
Fallback: if a kick-off time cannot be parsed, print the rows and stop; never silently
drop matches.
```

**Verification:** 0 snapshots after kick-off once kick-off is converted to UTC (the first version compared UTC with UK time, see AI_AUDIT #3); the Russian "Premier League" matches had already been removed when building `dataset_final_epure.csv`; 1.2% of snapshots change the odds, which confirmed that the match, not the snapshot, is the statistical unit; 275 matches × 19 features exported to `match_dataset_clean.csv`.

---

## Entry 2 — Point-in-time Elo ratings (Owner: Boris Danailov, Week 2)

**Bare prompt (v1):** "Add an Elo rating for each Premier League team using past-data.csv and add the Elo difference as a feature."

**Problem with v1:** one rating per team, computed with every result up to August 2022 and joined to matches from January 2022: look-ahead bias (AI_AUDIT #1).

**Constrained prompt (v2):**
```
Schema: past-data.csv (113,514 rows, 1993-2023, several leagues), columns Div, Date
(mixed formats: parse with pd.to_datetime(dayfirst=True, format="mixed")), HomeTeam,
AwayTeam, FTHG, FTAG, FTR in {H,D,A}. Keep Div in {"Premier League", "EFL Championship"}
(promoted teams need a rating) and drop rows with missing FTR.
Algorithm: sort by Date (stable sort), iterate row by row.
  E_home = 1 / (1 + 10 ** ((R_away - R_home - 60) / 400))   # home advantage = 60
  S_home = 1 / 0.5 / 0 for H / D / A;  K = 20;  new teams start at 1500.
  Store (R_home, R_away) in a dict keyed by (Date, HomeTeam, AwayTeam) BEFORE updating.
Join: map Winamax team names to past-data names with an explicit dict; print every
unmatched name and assert 0 missing elo_home / elo_away after the join.
Leakage boundary: the rating attached to a match must only depend on matches with
Date < match date (store before update, never after).
Form features: points and goal difference over the last 5 league matches with
Date strictly before the match (rolling window on shifted values, no current match).
Fallback: a team with fewer than 5 previous matches gets the mean over available matches.
```

**Verification:** 0 unmatched teams, 0 missing Elo after the join; ratings now change from one match to the next instead of being constant per team, and the Elo of a team in January 2022 no longer depends on its results of spring 2022.

---

## Entry 3 — Statistical tests and metric choice (Owner: Ahmed Ben Rejeb, Week 2)

**Bare prompt (v1):** "Analyse the relationship between each feature and the match result and evaluate the model with accuracy."

**Problem with v1:** Pearson correlation computed between features and FTR coded 0/1/2 (a nominal variable treated as numeric, AI_AUDIT #2), and accuracy proposed as the only metric although 22% of the matches are draws.

**Constrained prompt (v2):**
```
Data: match_dataset_clean.csv, 275 rows, 19 numeric features, target FTR nominal with
3 classes (H 46.2%, D 22.2%, A 31.6%).
1. Normality: scipy.stats.shapiro on each feature; report W and p.
2. Normality is the assumption of ANOVA: if Shapiro rejects it (p < 0.05) for most
   features, compare H/D/A with scipy.stats.kruskal (non-parametric) for ALL features
   so the results stay comparable; report H and p per feature.
3. Bookmaker favourite (argmax of implied probabilities) vs FTR: pd.crosstab +
   scipy.stats.chi2_contingency; report Cramér's V = sqrt(chi2 / (n * (min(r, c) - 1))).
4. Feature redundancy: Spearman (not Pearson) correlation matrix; list pairs with |rho| > 0.8.
5. Never compute Pearson correlation with FTR.
Metrics: log-loss (main, compares probabilities), multi-class Brier score and accuracy,
each with a 95% bootstrap interval on the test set. Report the prior (class
frequencies) and the bookmaker implied probabilities as benchmarks.
```

**Verification:** Shapiro rejects normality for most features → Kruskal-Wallis (H = 57.2 for the home implied probability, 49.2 for the Elo difference; margin and draw-odds change not significant); χ² = 47.6, p < 0.001, Cramér's V = 0.42; Spearman |ρ| = 0.95 between implied probabilities and Elo difference. Log-loss became the main metric of every later version.

---

## Entry 4 — Tuning, ensembles and MLP on a small sample (Owner: Boris Danailov, Week 3)

**Bare prompt (v1):** "Improve our logistic regression baseline: add voting, bagging, stacking and a neural network, tune them with GridSearchCV and compare them on the test set."

**Problem with v1:** large default ensembles and a deep network for 192 rows; bagging rebuilt as a plain `LogisticRegression(C=...)` on all 19 features instead of the tuned pipeline (AI_AUDIT #6); MLP with early stopping on a random 20% split, unstable across seeds (AI_AUDIT #7).

**Constrained prompt (v2):**
```
Constraints: X_tr = 192 matches x 19 features (chronological, Jan-Aug 2022),
X_te = 83 later matches, used ONCE at the very end. random_state=42 everywhere.
Preprocessing must stay inside a Pipeline (SimpleImputer(median) -> StandardScaler ->
[SelectKBest(f_classif)] -> model) so nothing is fitted on validation or test folds.
Tuning: GridSearchCV(cv=TimeSeriesSplit(5), scoring="neg_log_loss",
return_train_score=True); print best params, mean train log-loss and mean CV log-loss.
Grids (small on purpose):
  LogisticRegression: select__k in [5, 10, "all"], C in [0.003, 0.01, 0.03, 0.1, 0.3]
  SVC(probability=True): kernel in ["linear", "rbf"], C in [0.1, 0.3, 1], k as above
  RandomForest(n_estimators=300): max_depth [2,3,4], min_samples_leaf [10,20,30], max_features ["sqrt", 0.5]
  GradientBoosting: n_estimators [30,60,100], max_depth [1,2], learning_rate [0.02,0.05], subsample [0.7,1.0]
  MLPClassifier(max_iter=2000): hidden_layer_sizes [(4,),(8,),(16,8)], alpha [0.1,1,3,10], early_stopping [True, False]
Ensembles: reuse gs.best_estimator_ objects UNCHANGED.
  VotingClassifier(voting="soft"); BaggingClassifier(best_lr_pipeline, n_estimators=50,
  max_samples=0.8); StackingClassifier(final_estimator=LogisticRegression(C=0.1),
  cv=StratifiedKFold(5, shuffle=True, random_state=42), stack_method="predict_proba")
  -> explain why TimeSeriesSplit cannot be used for stacking (folds must cover all rows).
Stability: refit the chosen MLP with 10 seeds, report mean and std of the test log-loss.
Flag any model whose train log-loss is more than 0.1 below its CV log-loss as overfitting.
```

**Verification:** linear models train/CV gap ≤ 0.02, tree ensembles 0.15–0.18 (flagged); bagging now wraps the 5-feature tuned pipeline (test log-loss 0.970, best model); MLP 1 layer × 8 neurons, alpha = 10, test log-loss 1.015 ± 0.017 over 10 seeds.

---

## Entry 5 — Is the best model different from the market? (Owner: Ahmed Ben Rejeb, Week 3)

**Bare prompt (v1):** "Compare all our models with the bookmaker on the test set and tell us which model is the best."

**Problem with v1:** ranking by a single test score on 83 matches, no uncertainty, and the wording "our model beats…" suggested from point estimates.

**Constrained prompt (v2):**
```
Inputs: y_te (83 labels in {0,1,2}), proba_best and proba_book (83 x 3, rows sum to 1;
assert it), aligned on the same matches in the same order.
1. Per-match loss: l_i = -log(clip(p_i[y_i], 1e-15, 1)) for both models.
2. Paired bootstrap: d = l_best - l_book; rng = np.random.RandomState(42);
   2,000 resamples of the 83 indices WITH replacement, mean of d each time.
3. Report mean(d), the 2.5th and 97.5th percentiles, and whether 0 is inside.
4. Same bootstrap for accuracy of each model separately (percentile intervals).
Assumptions to state: matches are treated as independent; with n = 83 the interval is
wide. Wording rule: never write that a model "beats" the market if the 95% interval
contains 0; write "not significantly different".
Economic check: value-betting rule (bet 1 unit on argmax_k(p_k * o_k) if > 1),
report number of bets and ROI per model and for "always bet the favourite".
```

**Verification:** mean difference +0.023, 95% CI [−0.004; 0.048] → reported as "as good as the market, not better"; ROI −18.8% to −30.5% for the models vs −7.1% for the favourite.

---

## Entry 6 — Final report: claims, uncertainty and failure modes (Owner: Boris Danailov, Week 4)

**Bare prompt (v1):** "Write the final report in English, in LaTeX for the bonus, from what we already did."

**Problem with v1:** a bare request lets the model fill gaps with generic text, round or invent numbers, cite unverified references and describe planned work (Kelly staking, more seasons of data) as if it had been done.

**Constrained prompt (v2):**
```
Structure (course template): Business scope; Problem formalisation and methods
(algorithms, limitations); Methodology (data and sources, missing values, imbalance,
outliers, chronological split, implementation and hyperparameters); Results (metrics,
over/underfitting, imbalance, comparison with baseline and bookmaker); Discussion and
conclusion; Use of AI; References.
Sources of truth: ONLY the outputs of Week2_Analysis_Baseline_AutoML.ipynb and
Week3_Ensembles_NeuralNetwork.ipynb (seed 42) and the Week 1-3 reports. Every number in
the text must appear in a notebook output; do not round differently.
Uncertainty: give the bootstrap 95% intervals wherever a comparison is claimed.
Failure modes: draws never predicted, overfitting of complex models, n = 83 test
matches, season change; state them explicitly.
Not done = not claimed: Kelly sizing, extra seasons and calibration are "next steps".
References: only papers we actually used (Kaunitz 2017, Hubacek 2019, Bunker & Thabtah
2019, Breiman 1996, Efron & Tibshirani 1993, Kruskal & Wallis 1952, Pedregosa 2011,
Elo 1978, Ruta 2025), with full bibliographic details we can check.
Output: report/Report_Group_IF5.tex compiled with pdflatex, figures in report/figures/.
```

**Verification:** each table and figure of the report was checked against the notebook outputs (test metrics, CV scores, bootstrap interval, ROI, confusion matrices); the claim "draw probability never exceeds 32%" was checked on `match_dataset_clean.csv` (maximum 0.318) before being written; Kelly staking is stated as not implemented.
