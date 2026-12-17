# Final Project IAIDS 2023/2024 Even Semester

## Team Members
1. Rafi Ardiel Erinaldi
2. Ferdinand Raja Kenedy
3. Omar Khalif Muchzi
4. Hezekial Octora Yudha Tampubolon

## Essential Links:
1. [Final Docs](https://docs.google.com/document/d/1P6WLdoS2zVjA0lWE7uKvP_3-1Kb8yWcc1hebyaMZjMk/edit?usp=sharing)
2. [Final Presentation](https://www.canva.com/design/DAGG_Nsg8b0/SkS4ivwdy8ySgZ5OBJluUw/edit?utm_content=DAGG_Nsg8b0&utm_campaign=designshare&utm_medium=link2&utm_source=sharebutton)

## Rebuild (Dec 2026): the same ideas, evaluated properly

The original notebook fitted feature selection, PCA and the scaler on all 400 rows before splitting, scored one
80-row split, and refitted the scaler on the test set. The [`rebuild/`](rebuild) folder keeps the same ideas
(SPARQL imputation, top-5 correlated features per class, PCA, MinMax, Decision Tree / Random Forest / XGBoost) but
fits every step inside each fold of a repeated stratified 5-fold cross-validation.

What the evaluation covers ([`rebuild/results.md`](rebuild/results.md)):

- **Metrics chosen for the question:** macro-F1 (main), per-class precision/recall, confusion matrix, macro ROC-AUC,
  and log loss / Brier / calibration error for the quality of the probabilities.
- **Honest score:** macro-F1 **0.988** [95% CI 0.972-1.000] for the original pipeline, **0.999** with all features
  (intervals corrected for overlapping CV folds). A dummy baseline scores 0.067.
- **Model comparison:** paired corrected t-test on the same folds: no strong model is significantly better than the others.
- **Nested CV:** tuning features-per-class and PCA inside an inner CV gives 0.992; the tuner mostly drops PCA.
- **Error analysis:** 18 of 25 errors are wrong guesses of *hotel chain*, and every non-hotel entity it misses is
  thinly documented on Wikidata (e.g. REDjet: 10 properties vs a median of 20 for airlines).
- **Feature stability:** the properties picked per class (e.g. IATA/ICAO codes, airline hub, MusicBrainz ID) are
  picked in 25 of 25 folds.
- **Checks:** shuffled labels score at chance (no leakage); train and test rows look alike (adversarial ROC-AUC
  0.46); a learning curve shows 128 rows already reach 0.97; SPARQL imputation makes no significant difference
  (only 0.7% of values are missing); the 2024 leaky protocol is reproduced (1.000 on one split).

Run it (about 2 minutes, 5 tests):

```bash
uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/fetch_properties.py  # optional: refresh the cache
uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/evaluate.py
cd rebuild && uv run --no-project --with-requirements requirements.txt python -m pytest -q
```

