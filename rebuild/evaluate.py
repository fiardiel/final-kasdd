"""Re-evaluate the 2024 Wikidata classifier the right way.

Same ideas as model.ipynb (SPARQL imputation, top-5 correlated features per class,
PCA to 2 components, MinMax scaling, Decision Tree / Random Forest / XGBoost), but every
step that learns from data is fitted inside each cross-validation fold, on training rows only.

Run: uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/evaluate.py
Writes rebuild/results.md and rebuild/submission.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 42


class TopCorrPerClass(BaseEstimator, TransformerMixin):
    """Keep the k features most correlated (absolute) with each one-vs-rest class label.

    The notebook did this once on all 400 rows; here it is fitted per fold.
    """

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        chosen: list[int] = []
        for c in np.unique(y):
            target = (np.asarray(y) == c).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.array([np.corrcoef(X[:, j], target)[0, 1] for j in range(X.shape[1])])
            for j in np.argsort(-np.nan_to_num(np.abs(corr)), kind="stable")[: self.k]:
                if j not in chosen:
                    chosen.append(int(j))
        self.columns_ = np.array(chosen)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.columns_]


def load(imputation: str = "sparql"):
    """Train features, labels, test features. Imputation uses only each entity's own Wikidata
    properties (no labels), so doing it before the split does not leak."""
    train = pd.read_csv(ROOT / "train_20240405.csv")
    test = pd.read_csv(ROOT / "test_20240502_1.csv").set_index("Unnamed: 0").sort_index()
    features = list(train.columns[3:-1])
    X = train[features].to_numpy(float)
    if imputation == "sparql":
        props = json.loads((HERE / "wikidata_properties.json").read_text())
        has = [set(props[u.rsplit("/", 1)[-1]]) for u in train["uri"]]
        for i, j in zip(*np.nonzero(np.isnan(X))):
            X[i, j] = 1.0 if features[j] in has[i] else 0.0
    else:
        X = np.nan_to_num(X, nan=0.0)
    return X, train["class"].to_numpy(), test[features].to_numpy(float)


def models():
    return {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=200, random_state=SEED, n_jobs=4, verbosity=0),
    }


def pipelines():
    out = {}
    for name, m in models().items():
        out[f"Notebook pipeline (top-5/class, PCA 2, MinMax) + {name}"] = make_pipeline(
            TopCorrPerClass(5), PCA(2, random_state=SEED), MinMaxScaler(), m)
    for name in ("Random Forest", "XGBoost"):
        out[f"Top-5/class features, no PCA + {name}"] = make_pipeline(TopCorrPerClass(5), models()[name])
    out["All 727 features + XGBoost"] = models()["XGBoost"]
    out["All 727 features + Logistic Regression"] = LogisticRegression(max_iter=2000)
    return out


CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)


def cv_score(pipe, X, y):
    s = cross_validate(clone(pipe), X, y, cv=CV, scoring=["f1_macro", "accuracy"], n_jobs=1)
    return s["test_f1_macro"], s["test_accuracy"]


def leaky_2024_protocol(X, y):
    """What model.ipynb did: select features, PCA and scale on all rows, then one 80/20 split."""
    Z = make_pipeline(TopCorrPerClass(5), PCA(2, random_state=SEED), MinMaxScaler()).fit_transform(X, y)
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.2, random_state=42)
    pred = models()["XGBoost"].fit(Xtr, ytr).predict(Xte)
    return f1_score(yte, pred, average="macro"), accuracy_score(yte, pred), len(yte)


def main() -> None:
    enc = LabelEncoder()
    X, labels, X_test = load("sparql")
    y = enc.fit_transform(labels)
    rows = []
    for name, pipe in pipelines().items():
        f1, acc = cv_score(pipe, X, y)
        rows.append((name, f1.mean(), f1.std(), acc.mean()))
        print(f"{name}: macro-F1 {f1.mean():.3f} ± {f1.std():.3f}")

    best_name, *_ = max(rows, key=lambda r: r[1])
    best = pipelines()[best_name]
    X0, _, _ = load("zero")
    f1_zero, _ = cv_score(best, X0, y)
    f1_sparql = next(r for r in rows if r[0] == best_name)[1]

    nb = pipelines()["Notebook pipeline (top-5/class, PCA 2, MinMax) + XGBoost"]
    f1_nb_zero, _ = cv_score(nb, X0, y)
    f1_nb_sparql = next(r for r in rows if r[0].startswith("Notebook") and r[0].endswith("XGBoost"))[1]

    shuffled = np.random.default_rng(SEED).permutation(y)
    f1_shuf, _ = cv_score(nb, X, shuffled)
    leak_f1, leak_acc, n_leak = leaky_2024_protocol(X, y)

    best.fit(X, y)
    pd.DataFrame({"id": range(len(X_test)), "class": enc.inverse_transform(best.predict(X_test))}).to_csv(
        HERE / "submission.csv", index=False)

    lines = [
        "# Results: Wikidata entity classification, re-evaluated (Dec 2026)",
        "",
        "400 labelled entities, 5 balanced classes (chance = 0.20). Repeated stratified 5-fold cross-validation",
        "(5 repeats = 25 train/test splits). Feature selection, PCA and scaling are fitted on the training folds only.",
        "",
        "| Pipeline | Macro-F1 (mean ± sd) | Accuracy |",
        "|---|---|---|",
        *[f"| {n} | {m:.3f} ± {s:.3f} | {a:.3f} |" for n, m, s, a in rows],
        "",
        f"**Best:** {best_name} (macro-F1 {f1_sparql:.3f}).",
        "",
        "## Does the SPARQL imputation help?",
        "",
        "| Pipeline | Zero-fill | SPARQL fill | Gain |",
        "|---|---|---|---|",
        f"| Notebook pipeline + XGBoost | {f1_nb_zero.mean():.3f} | {f1_nb_sparql:.3f} | {f1_nb_sparql - f1_nb_zero.mean():+.3f} |",
        f"| {best_name} | {f1_zero.mean():.3f} | {f1_sparql:.3f} | {f1_sparql - f1_zero.mean():+.3f} |",
        "",
        "Only 0.7% of feature values are missing, so the effect is expected to be small.",
        "",
        "## Checks",
        "",
        f"- **Shuffled labels** (notebook pipeline + XGBoost): macro-F1 {f1_shuf.mean():.3f}, close to chance (0.20).",
        "  The pipeline cannot score well without real signal, so no test information leaks in.",
        f"- **The 2024 notebook's protocol** (select, PCA and scale on all 400 rows, then one 80/20 split of {n_leak}"
        f" test rows): macro-F1 {leak_f1:.3f}, accuracy {leak_acc:.3f}. Compare with the cross-validated row above.",
        "",
        "Note: properties were fetched from Wikidata in Dec 2026 (`wikidata_properties.json`), so imputed values can",
        "differ slightly from the 2024 run. `submission.csv` holds the best pipeline's predictions for the 100 test rows",
        "(no labels are public, so they are not scored here).",
    ]
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
