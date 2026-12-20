# CONTRIBUTIONS — Group IF5

| Module | Content | Owner | Files |
|---|---|---|---|
| M1 — Data ingestion and cleaning | Loading the Winamax snapshots, UTC/UK time-zone check, removal of in-play odds, team-name mapping, one row per match, export of the clean dataset | Ahmed Ben Rejeb | Week2_Analysis_Baseline_AutoML.ipynb (sections 1–2), match_dataset_clean.csv |
| M2 — Feature engineering | Odds features (open/close, change, volatility, implied probabilities, margin), point-in-time Elo ratings, form over the last 5 matches | Boris Danailov | Week2_Analysis_Baseline_AutoML.ipynb (section 2) |
| M3 — Statistical analysis and preprocessing | Target distribution, Shapiro-Wilk, Kruskal-Wallis, chi-squared / Cramér's V, Spearman correlations, preprocessing choices; Week 3: paired bootstrap comparison with the bookmaker and critical analysis | Ahmed Ben Rejeb | Week2_Analysis_Baseline_AutoML.ipynb (section 3), Week3_Ensembles_NeuralNetwork.ipynb (sections 6–8) |
| M4 — Modelling and evaluation | Chronological split and TimeSeriesSplit validation, benchmarks, logistic regression baseline and calibration, AutoML v0.1, bootstrap confidence intervals; Week 3: tuned models (v0.2), voting / bagging / stacking (v0.3), MLP neural network (v0.4), value-betting check | Boris Danailov | Week2_Analysis_Baseline_AutoML.ipynb (sections 4–8), Week3_Ensembles_NeuralNetwork.ipynb (sections 1–5, 7) |
| Week 4 — Final report and presentation | Final report in LaTeX (`report/Report_Group_IF5.tex` → PDF), English presentation (PowerPoint and web version) | Boris Danailov (report assembly, slides 1–4, 6, 8–10, 12–13); Ahmed Ben Rejeb (statistical sections 3.2 and 4.3 of the report, slides 5, 7 and 11) | `report/`, `presentation/` |

Project lead: Boris Danailov.

AI use: every high-stakes AI interaction is logged in `PROMPT_LOG.md` (6 entries: Boris 1, 2, 4, 6; Ahmed 3, 5) and every flaw caught in AI outputs in `AI_AUDIT.md` (7 entries: Boris 1, 3, 5, 6; Ahmed 2, 4, 7).
