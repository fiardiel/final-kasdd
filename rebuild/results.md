# Results: Wikidata entity classification, re-evaluated (Dec 2026)

400 labelled entities, 5 balanced classes (chance = 0.20). Repeated stratified 5-fold cross-validation
(5 repeats = 25 train/test splits). Feature selection, PCA and scaling are fitted on the training folds only.

| Pipeline | Macro-F1 (mean ± sd) | Accuracy |
|---|---|---|
| Notebook pipeline (top-5/class, PCA 2, MinMax) + Decision Tree | 0.996 ± 0.008 | 0.997 |
| Notebook pipeline (top-5/class, PCA 2, MinMax) + Random Forest | 0.998 ± 0.006 | 0.998 |
| Notebook pipeline (top-5/class, PCA 2, MinMax) + XGBoost | 0.988 ± 0.014 | 0.988 |
| Top-5/class features, no PCA + Random Forest | 0.995 ± 0.007 | 0.995 |
| Top-5/class features, no PCA + XGBoost | 0.995 ± 0.007 | 0.995 |
| All 727 features + XGBoost | 0.999 ± 0.005 | 0.999 |
| All 727 features + Logistic Regression | 0.997 ± 0.005 | 0.998 |

**Best:** All 727 features + XGBoost (macro-F1 0.999).

## Does the SPARQL imputation help?

| Pipeline | Zero-fill | SPARQL fill | Gain |
|---|---|---|---|
| Notebook pipeline + XGBoost | 0.989 | 0.988 | -0.001 |
| All 727 features + XGBoost | 0.995 | 0.999 | +0.004 |

Only 0.7% of feature values are missing, so the effect is expected to be small.

## Checks

- **Shuffled labels** (notebook pipeline + XGBoost): macro-F1 0.166, close to chance (0.20).
  The pipeline cannot score well without real signal, so no test information leaks in.
- **The 2024 notebook's protocol** (select, PCA and scale on all 400 rows, then one 80/20 split of 80 test rows): macro-F1 1.000, accuracy 1.000. Compare with the cross-validated row above.

Note: properties were fetched from Wikidata in Dec 2026 (`wikidata_properties.json`), so imputed values can
differ slightly from the 2024 run. `submission.csv` holds the best pipeline's predictions for the 100 test rows
(no labels are public, so they are not scored here).
