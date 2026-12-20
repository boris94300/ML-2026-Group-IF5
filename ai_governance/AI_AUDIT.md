# AI_AUDIT — Group IF5 (Boris Danailov, Ahmed Ben Rejeb)

| # | Flaw found in AI output | Root cause | Fix | Found by |
|---|---|---|---|---|
| 1 | Elo ratings computed with matches played up to August 2022, applied to matches from January 2022 | The AI computed one "current" rating per team instead of a point-in-time rating (look-ahead bias) | Elo recomputed chronologically, rating stored before each match | Boris Danailov |
| 2 | Pearson correlation between features and the target coded H=0, D=1, A=2 | The AI treated a nominal target as numeric | Kruskal-Wallis (non-normal features) and chi-squared / Cramér's V | Ahmed Ben Rejeb |
| 3 | In-play filter compared UTC snapshot times with UK local kick-off times | The AI ignored time zones and daylight saving time | Kick-off converted from Europe/London to UTC before filtering | Boris Danailov |
| 4 | Threshold "odds gap < 0.5" for balanced matches chosen by looking at the whole dataset, then used as a model feature | Selection on the full data, including future test matches | Feature removed; thresholds and feature selection now learned inside the pipeline on training folds only | Ahmed Ben Rejeb |
| 5 | Notebook text described the stacking meta-model as a logistic regression while the code used a random forest | The AI edited the code without updating the explanation | Old stacking notebook not reused; text and code checked together | Boris Danailov |
| 6 | Bagging was applied to a plain logistic regression on all 19 features instead of the tuned pipeline (5 selected features), giving a different model (test accuracy 0.458, 8 draw predictions) | The AI rebuilt the base model from its hyperparameter C only and dropped the feature-selection step | The tuned pipeline itself is wrapped in BaggingClassifier (test log-loss 0.970) | Boris Danailov |
| 7 | The first MLP used early stopping on a random 20% of only 192 matches: its test log-loss varied from 0.97 to 1.59 depending on the random seed | Early stopping on a tiny, randomly chosen validation set makes training unstable | Early stopping added as a hyperparameter, stronger L2 penalty in the grid, stability checked over 10 seeds (std 0.017) | Ahmed Ben Rejeb |
