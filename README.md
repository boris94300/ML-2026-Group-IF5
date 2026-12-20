# Can We Beat the Bookmaker? — Group IF5, ML-2026 (ESILV)

**Boris Danailov · Ahmed Ben Rejeb**

🔗 **Repository:** https://github.com/boris94300/ML-2026-Group-IF5 · **Web presentation:** https://soutenance-web-en.vercel.app · **Final report:** [`report/Report_Group_IF5.pdf`](report/Report_Group_IF5.pdf)

Predicting Premier League match outcomes (home win / draw / away win) from pre-match Winamax odds, point-in-time Elo ratings and recent form, and testing whether the predictions beat the bookmaker.

**Result:** the best model (bagging of 50 regularised logistic regressions) reaches a test log-loss of 0.970 vs 0.989 for the baseline and 0.948 for the bookmaker's closing odds. Paired bootstrap of the difference with the bookmaker: +0.023, 95% CI [−0.004; 0.048] → as good as the market, not better. Every value-betting strategy loses money on the test set.

## Contents
| Path | Content |
|---|---|
| `report/Report_Group_IF5.pdf` | **Final report** (LaTeX source `Report_Group_IF5.tex`, figures in `report/figures/`) |
| `notebooks/Week2_Analysis_Baseline_AutoML.ipynb` | Data cleaning, 19 pre-match features, statistical tests, baseline, AutoML v0.1 (`.html` = executed version) |
| `notebooks/Week3_Ensembles_NeuralNetwork.ipynb` | Tuned models (v0.2), ensembles (v0.3), MLP (v0.4), bootstrap vs bookmaker, betting test |
| `data/` | `dataset_final_epure.csv` (Winamax snapshots), `past-data.csv` (historical results for Elo/form), `match_dataset_clean.csv` (created by the Week 2 notebook) |
| `ai_governance/` | `CONTRIBUTIONS.md` (module ownership), `PROMPT_LOG.md` (6 constrained prompts), `AI_AUDIT.md` (7 flaws caught in AI outputs) |
| `presentation/` | Final presentation: `Final_Presentation_Group_IF5.pptx` (13 slides) and `index.html` (web version, opens in any browser; click the `</>` buttons to show the code) |
| `report/previous_weeks/` | Week 1 specification, Week 2 and Week 3 reports |

## Reproduce
```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute Week2_Analysis_Baseline_AutoML.ipynb   # creates data/match_dataset_clean.csv
jupyter nbconvert --to notebook --execute Week3_Ensembles_NeuralNetwork.ipynb
```
Relative paths only, `random_state=42` everywhere. Rebuild the report with `cd report && pdflatex Report_Group_IF5.tex` (twice).

## Use of AI
Claude (Anthropic) was used as an engineering accelerator under the course AI policy. All high-stakes prompts and every flaw caught in AI outputs are documented in `ai_governance/`; both authors audited every result.

## Data provenance
Winamax odds were scraped by an external contributor (AWS Lambda every ~50 s, one CSV per snapshot in S3). Match results and history: football-data.
