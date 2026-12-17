# Results: Wikidata entity classification, re-evaluated (Dec 2026)

400 labelled entities, 5 classes with 80 each. Repeated stratified 5-fold cross-validation (5 repeats = 25
train/test splits). Feature selection, PCA and scaling are fitted on the training folds only.

## Which metrics, and why

- **Macro-F1 (main metric):** F1 balances precision and recall; *macro* averages it over the 5 classes with equal
  weight, so a weak class cannot hide. Classes are balanced here, so accuracy is not misleading, but it says
  nothing about *which* class fails. That is what per-class precision/recall and the confusion matrix are for.
- **Macro ROC-AUC (one-vs-rest):** how well the scores *rank* each class above the others, at any threshold.
- **Log loss, Brier score, ECE:** quality of the *probabilities*. A model can pick the right class yet be badly
  over-confident; these catch that (lower is better; ECE = average gap between confidence and accuracy).
- **95% intervals and p-values** use the Nadeau & Bengio correction: CV folds share training rows, so a plain
  standard error is too optimistic. p = chance that a model is really as good as the best one (paired, same folds).

## 1. Models

| Pipeline | Macro-F1 [95% CI] | Accuracy | ROC-AUC | Log loss | Brier | ECE | p vs best |
|---|---|---|---|---|---|---|---|
| Baseline: always the most common class | **0.067** [0.067, 0.067] | 0.200 | 0.500 | 1.609 | 0.800 | 0.000 | 0.00 |
| Notebook pipeline + Decision Tree | **0.996** [0.988, 1.000] | 0.997 | 0.998 | 0.126 | 0.007 | 0.003 | 0.47 |
| Notebook pipeline + Random Forest | **0.998** [0.991, 1.000] | 0.998 | 0.999 | 0.048 | 0.007 | 0.008 | 0.60 |
| Notebook pipeline + XGBoost | **0.988** [0.972, 1.000] | 0.988 | 0.998 | 0.055 | 0.020 | 0.004 | 0.11 |
| Top-5/class features, no PCA + XGBoost | **0.992** [0.980, 1.000] | 0.991 | 1.000 | 0.043 | 0.016 | 0.009 | 0.16 |
| All 727 features + Logistic Regression | **0.997** [0.992, 1.000] | 0.998 | 1.000 | 0.030 | 0.007 | 0.024 | 0.71 |
| All 727 features + XGBoost | **0.999** [0.993, 1.000] | 0.999 | 1.000 | 0.023 | 0.006 | 0.017 | best |

**Best:** All 727 features + XGBoost. Every real model beats the baseline by far, but none of the other 5 models is significantly worse than the best
(p < 0.05): on 400 rows they are about equally good, so a simple one is fine.
The Decision Tree has the highest log loss of the real models (0.126): it only says 0% or 100%, so each mistake
is punished hard. The baseline shows why one metric is not enough: its probabilities are perfectly calibrated
(ECE 0) yet useless (macro-F1 0.067).

## 2. Tuning without cheating (nested CV)

Tuning k (features per class) and PCA inside an inner 3-fold CV, then scoring on the untouched outer fold:
macro-F1 **0.992** [0.981, 1.000]. Settings chosen across the 25 outer folds: k=3, no PCA (11), k=10, PCA 5 (4), k=3, PCA 2 (3), k=10, no PCA (3), k=3, PCA 5 (2), k=5, PCA 5 (2).
Tuning on the same folds you report would overstate the score; nested CV keeps the estimate honest.

## 3. Per class (Notebook pipeline + XGBoost vs All 727 features + XGBoost)

| Class | Precision | Recall | F1 | F1 (XGBoost, all features) |
|---|---|---|---|---|
| airline | 0.995 | 0.983 | 0.989 | 0.997 |
| football club | 0.988 | 1.000 | 0.994 | 1.000 |
| hotel chain | 0.956 | 0.988 | 0.972 | 0.998 |
| international airport | 1.000 | 0.975 | 0.987 | 1.000 |
| rock band | 1.000 | 0.993 | 0.996 | 1.000 |

Confusion matrix, Notebook pipeline + XGBoost (rows = true class, columns = predicted; 5 repeats pooled, 2,000 predictions):

| true \ predicted | airline | football club | hotel chain | international airport | rock band |
|---|---|---|---|---|---|
| airline | 393 | 0 | 7 | 0 | 0 |
| football club | 0 | 400 | 0 | 0 | 0 |
| hotel chain | 2 | 3 | 395 | 0 | 0 |
| international airport | 0 | 2 | 8 | 390 | 0 |
| rock band | 0 | 0 | 3 | 0 | 397 |

## 4. Error analysis

Entities the notebook pipeline got wrong in at least one of the 5 repeats (11 of 400):

| Entity | True class | Usually predicted as | Wrong in | Wikidata properties |
|---|---|---|---|---|
| Brest Airport | international airport | hotel chain | 5/5 | 18 (class median 31) |
| International Airport El Jagüel | international airport | hotel chain | 5/5 | 12 (class median 31) |
| REDjet | airline | hotel chain | 5/5 | 10 (class median 20) |
| Nemo | rock band | hotel chain | 2/5 | 15 (class median 64) |
| Euroberlin France | airline | hotel chain | 2/5 | 10 (class median 20) |
| Blitz | rock band | hotel chain | 1/5 | 20 (class median 64) |
| Leonardo Hotels | hotel chain | airline | 1/5 | 15 (class median 17) |
| Mercure Hotels | hotel chain | airline | 1/5 | 24 (class median 17) |
| Best Western Hotels & Resorts | hotel chain | football club | 1/5 | 33 (class median 17) |
| H10 Hotels | hotel chain | football club | 1/5 | 11 (class median 17) |
| AZIMUT Hotels Company | hotel chain | football club | 1/5 | 22 (class median 17) |

**Pattern:** 18 of the 25 wrong predictions are guesses of *hotel chain*. Every non-hotel entity it
gets wrong is thinly documented on Wikidata (far fewer properties than its class median); the hotel chains it
misses fail in only 1 of 5 repeats, so those are borderline cases rather than a pattern. Hotel chains are thin
too (median 17 properties) and their top properties are generic company IDs, so a sparse entity of any
class lands near them. Two PCA components blur this further; using all features lifts hotel-chain F1 from
0.972 to 0.998. The fix is more information per entity, not more entities.

## 5. What the model relies on (feature-selection stability)

How often each property was among the top-5 for its class across the 25 training folds. Picked 25/25 means the
choice is stable, not a fluke of one split:

| Class | Most-picked properties (times picked / 25) |
|---|---|
| airline | ICAO airline designator (25/25); IATA airline designator (25/25); airline hub (25/25); callsign of airline (25/25); item operated (24/25) |
| football club | sport (25/25); league or competition (25/25); FBref squad ID (25/25); category for members of a team (25/25); head coach (25/25) |
| hotel chain | OSM Name Suggestion Index ID (25/25); industry (25/25); product or material produced (22/25); Crunchbase organization ID (21/25); Freebase ID (21/25) |
| international airport | elevation above sea level (25/25); ICAO airport code (25/25); GeoNames ID (25/25); place served by transport hub (25/25); IATA airport code (25/25) |
| rock band | Discogs artist ID (25/25); MusicBrainz artist ID (25/25); genre (25/25); AllMusic artist ID (25/25); country of origin (16/25) |

## 6. More checks

| Check | Result | What it shows |
|---|---|---|
| SPARQL fill vs zero-fill (notebook pipeline) | 0.988 vs 0.989 (p = 0.82) | Only 0.7% of values are missing, so filling them well barely matters here |
| SPARQL fill vs zero-fill (All 727 features + XGBoost) | 0.999 vs 0.995 (p = 0.27) | Same |
| Shuffled labels (notebook pipeline) | 0.163 | Near chance (0.20): no information leaks |
| Train vs test look-alike (adversarial ROC-AUC) | 0.461 ± 0.047 | Near 0.5 means the test rows look like the training rows, so CV scores should carry over |
| The 2024 notebook's protocol (one leaky split, 80 rows) | 1.000 | Fitting on all rows first, then splitting, inflates the score |

Learning curve (macro-F1 on the test fold vs training rows used):

| Training rows | Notebook pipeline + XGBoost | All 727 features + XGBoost |
|---|---|---|
| 16 | 0.646 ± 0.141 | 0.872 ± 0.053 |
| 32 | 0.869 ± 0.051 | 0.934 ± 0.038 |
| 64 | 0.931 ± 0.042 | 0.968 ± 0.022 |
| 128 | 0.966 ± 0.021 | 0.991 ± 0.011 |
| 224 | 0.983 ± 0.015 | 0.996 ± 0.008 |
| 320 | 0.988 ± 0.014 | 0.999 ± 0.005 |

With 128 training rows the models already reach 0.966 and 0.991; the last ~200 rows add
only 0.021 and 0.008. More labelled entities would help little: which properties an entity
has nearly gives away its class.

Note: properties were fetched from Wikidata in Dec 2026 (`wikidata_properties.json`), so imputed values can
differ slightly from the 2024 run. `submission.csv` holds the best pipeline's predictions for the 100 test rows
(their labels are not public, so they are not scored here).
