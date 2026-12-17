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

- Honest score: **macro-F1 0.99** (notebook pipeline + XGBoost 0.988 ± 0.014; all features + XGBoost 0.999 ± 0.005).
  The task is easy: which properties an entity has almost gives away its class.
- Shuffled-label check: 0.166 macro-F1, near chance (0.20), so nothing leaks.
- The SPARQL imputation makes no clear difference here (only 0.7% of values are missing).

Full table: [`rebuild/results.md`](rebuild/results.md). Run it:

```bash
uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/fetch_properties.py  # optional: refresh the cache
uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/evaluate.py
cd rebuild && uv run --no-project --with-requirements requirements.txt python -m pytest -q
```

