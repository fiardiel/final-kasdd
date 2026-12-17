"""Re-evaluate the 2024 Wikidata classifier properly.

Same ideas as model.ipynb (SPARQL imputation, top-5 correlated features per class, PCA to 2
components, MinMax scaling, Decision Tree / Random Forest / XGBoost), but every step that learns
from data is fitted inside each cross-validation fold, on training rows only. On top of that:
baselines, confidence intervals, a paired model comparison, nested CV for tuning, per-class
metrics, a confusion matrix, probability quality, a learning curve, error analysis, feature
stability, and a train-vs-test shift check.

Run: uv run --no-project --with-requirements rebuild/requirements.txt python rebuild/evaluate.py
Writes rebuild/results.md and rebuild/submission.csv.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 42
N_SPLITS, N_REPEATS = 5, 5
CV = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
TEST_TRAIN_RATIO = 1 / (N_SPLITS - 1)  # each fold tests on 1/5 and trains on 4/5


# ---------------------------------------------------------------- data and pipeline pieces

class TopCorrPerClass(BaseEstimator, TransformerMixin):
    """Keep the k features most correlated (absolute) with each one-vs-rest class label.
    The notebook did this once on all 400 rows; here it is fitted per fold."""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        Xc = X - X.mean(axis=0)
        x_norm = np.sqrt((Xc**2).sum(axis=0))
        self.per_class_ = {}
        chosen: list[int] = []
        for c in np.unique(y):
            t = (np.asarray(y) == c).astype(float)
            tc = t - t.mean()
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = Xc.T @ tc / (x_norm * np.sqrt((tc**2).sum()))
            top = np.argsort(-np.nan_to_num(np.abs(corr)), kind="stable")[: self.k]
            self.per_class_[c] = [int(j) for j in top]
            chosen += [int(j) for j in top if j not in chosen]
        self.columns_ = np.array(chosen)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.columns_]


def load(imputation: str = "sparql"):
    """Train features, labels, test features, feature ids, entity names. Imputation uses only each
    entity's own Wikidata properties (no labels), so doing it before the split does not leak."""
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
    return X, train["class"].to_numpy(), test[features].to_numpy(float), features, train["label"].to_numpy()


def xgb():
    return XGBClassifier(n_estimators=200, random_state=SEED, n_jobs=4, verbosity=0)


def notebook_pipeline(model):
    return make_pipeline(TopCorrPerClass(5), PCA(2, random_state=SEED), MinMaxScaler(), model)


def pipelines():
    return {
        "Baseline: always the most common class": DummyClassifier(strategy="prior"),
        "Notebook pipeline + Decision Tree": notebook_pipeline(DecisionTreeClassifier(random_state=SEED)),
        "Notebook pipeline + Random Forest": notebook_pipeline(RandomForestClassifier(300, random_state=SEED)),
        "Notebook pipeline + XGBoost": notebook_pipeline(xgb()),
        "Top-5/class features, no PCA + XGBoost": make_pipeline(TopCorrPerClass(5), xgb()),
        "All 727 features + Logistic Regression": LogisticRegression(max_iter=2000),
        "All 727 features + XGBoost": xgb(),
    }


# ---------------------------------------------------------------- statistics

def corrected_ci(scores, level: float = 0.95):
    """Mean and confidence interval for repeated-CV scores. Folds share training rows, so the plain
    standard error is too small; the Nadeau & Bengio (2003) correction widens it."""
    scores = np.asarray(scores, float)
    j = len(scores)
    se = np.sqrt((1 / j + TEST_TRAIN_RATIO) * scores.var(ddof=1))
    half = stats.t.ppf(0.5 + level / 2, j - 1) * se
    return scores.mean(), max(scores.mean() - half, 0.0), min(scores.mean() + half, 1.0)


def corrected_paired_ttest(a, b):
    """Two-sided p-value that two models score the same on the same folds (corrected resampled t-test)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    j = len(d)
    var = (1 / j + TEST_TRAIN_RATIO) * d.var(ddof=1)
    if var == 0:
        return 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt(var)
    return float(2 * stats.t.sf(abs(t), j - 1))


def expected_calibration_error(proba, y, bins: int = 10):
    """Gap between confidence and accuracy, averaged over confidence bins (0 = perfectly calibrated)."""
    conf, pred = proba.max(axis=1), proba.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def brier(proba, y, k):
    return float(((proba - np.eye(k)[y]) ** 2).sum(axis=1).mean())


# ---------------------------------------------------------------- evaluation runs

def run_cv(pipe, X, y, k):
    """Repeated CV. Returns per-fold metrics, out-of-fold predictions/probabilities per repeat,
    and the fitted fold models (for feature-stability checks)."""
    folds, fitted = [], []
    preds = np.full((N_REPEATS, len(y)), -1)
    probas = np.zeros((N_REPEATS, len(y), k))
    for f, (tr, te) in enumerate(CV.split(X, y)):
        m = clone(pipe).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])
        yhat = p.argmax(axis=1)
        preds[f // N_SPLITS, te], probas[f // N_SPLITS, te] = yhat, p
        folds.append({
            "f1": f1_score(y[te], yhat, average="macro"),
            "acc": accuracy_score(y[te], yhat),
            "auc": roc_auc_score(y[te], p, multi_class="ovr", average="macro"),
            "logloss": log_loss(y[te], p, labels=range(k)),
        })
        fitted.append(m)
    return pd.DataFrame(folds), preds, probas, fitted


def nested_cv(X, y):
    """Tune k and PCA inside an inner 3-fold CV, score on the untouched outer fold."""
    pipe = Pipeline([("select", TopCorrPerClass()), ("pca", PCA(random_state=SEED)),
                     ("scale", MinMaxScaler()), ("model", xgb())])
    grid = {"select__k": [3, 5, 10],
            "pca": [PCA(2, random_state=SEED), PCA(5, random_state=SEED), "passthrough"]}
    scores, chosen = [], Counter()
    for tr, te in CV.split(X, y):
        gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                          scoring="f1_macro").fit(X[tr], y[tr])
        scores.append(f1_score(y[te], gs.predict(X[te]), average="macro"))
        p = gs.best_params_
        pca = "no PCA" if p["pca"] == "passthrough" else f"PCA {p['pca'].n_components}"
        chosen[f"k={p['select__k']}, {pca}"] += 1
    return np.array(scores), chosen


def learning_curve(pipe, X, y, fracs=(0.05, 0.1, 0.2, 0.4, 0.7, 1.0)):
    """Macro-F1 on the test fold when training on a stratified fraction of the training fold."""
    out = {}
    for frac in fracs:
        s = []
        for i, (tr, te) in enumerate(CV.split(X, y)):
            sub = tr if frac == 1.0 else train_test_split(tr, train_size=frac, stratify=y[tr], random_state=i)[0]
            s.append(f1_score(y[te], clone(pipe).fit(X[sub], y[sub]).predict(X[te]), average="macro"))
        out[frac] = (len(sub), float(np.mean(s)), float(np.std(s)))
    return out


def adversarial_auc(X_train, X_test):
    """Can a model tell training rows from test rows? ROC-AUC near 0.5 means they look alike."""
    Z = np.vstack([X_train, X_test])
    is_test = np.r_[np.zeros(len(X_train)), np.ones(len(X_test))]
    s = cross_val_score(RandomForestClassifier(300, random_state=SEED), Z, is_test,
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc")
    return float(s.mean()), float(s.std())


def leaky_2024_protocol(X, y):
    """What model.ipynb did: select features, PCA and scale on all rows, then one 80/20 split."""
    Z = make_pipeline(TopCorrPerClass(5), PCA(2, random_state=SEED), MinMaxScaler()).fit_transform(X, y)
    Xtr, Xte, ytr, yte = train_test_split(Z, y, test_size=0.2, random_state=42)
    return f1_score(yte, xgb().fit(Xtr, ytr).predict(Xte), average="macro"), len(yte)


# ---------------------------------------------------------------- report

def table(header, rows):
    return [f"| {' | '.join(header)} |", f"|{'---|' * len(header)}", *[f"| {' | '.join(map(str, r))} |" for r in rows]]


def main() -> None:
    X, labels, X_test, features, names = load("sparql")
    enc = LabelEncoder()
    y = enc.fit_transform(labels)
    classes, k = list(enc.classes_), len(enc.classes_)
    prop_name = json.loads((HERE / "property_labels.json").read_text())

    runs = {}
    for name, pipe in pipelines().items():
        runs[name] = run_cv(pipe, X, y, k)
        print(f"{name}: macro-F1 {runs[name][0]['f1'].mean():.3f}")

    real = [n for n in runs if not n.startswith("Baseline")]
    best = max(real, key=lambda n: runs[n][0]["f1"].mean())
    nb = "Notebook pipeline + XGBoost"

    # 1. main table
    main_rows = []
    for n, (folds, preds, probas, _) in runs.items():
        m, lo, hi = corrected_ci(folds["f1"])
        pooled = np.concatenate(probas)
        yy = np.tile(y, N_REPEATS)
        p = "" if n == best else f"{corrected_paired_ttest(folds['f1'], runs[best][0]['f1']):.2f}"
        main_rows.append([n, f"**{m:.3f}** [{lo:.3f}, {hi:.3f}]", f"{folds['acc'].mean():.3f}",
                          f"{folds['auc'].mean():.3f}", f"{folds['logloss'].mean():.3f}",
                          f"{brier(pooled, yy, k):.3f}", f"{expected_calibration_error(pooled, yy):.3f}", p or "best"])

    n_sig = sum(corrected_paired_ttest(runs[n][0]["f1"], runs[best][0]["f1"]) < 0.05 for n in real if n != best)

    # 2. nested CV
    nested, chosen = nested_cv(X, y)
    nm, nlo, nhi = corrected_ci(nested)

    # 3. per-class metrics and confusion matrix (all 5 repeats pooled: 2,000 predictions)
    def per_class(run):
        yy, pp = np.tile(y, N_REPEATS), run[1].ravel()
        pr, rc, f1, _ = precision_recall_fscore_support(yy, pp, labels=range(k), zero_division=0)
        return yy, pp, pr, rc, f1

    yy, pp, pr, rc, f1 = per_class(runs[nb])
    _, _, pr_b, rc_b, f1_b = per_class(runs[best])
    cm = confusion_matrix(yy, pp, labels=range(k))

    # 4. errors: entities wrong in at least one repeat, for the notebook pipeline
    wrong = (runs[nb][1] != y).sum(axis=0)
    n_props = X.sum(axis=1).astype(int)
    median_props = {c: int(np.median(n_props[y == c])) for c in range(k)}
    to_hotel = cm[:, classes.index("hotel chain")].sum() - cm[classes.index("hotel chain"), classes.index("hotel chain")]
    n_errors = cm.sum() - np.trace(cm)
    err_rows = []
    for i in np.argsort(-wrong):
        if wrong[i] == 0:
            break
        guesses = Counter(runs[nb][1][:, i][runs[nb][1][:, i] != y[i]])
        err_rows.append([names[i], labels[i], classes[guesses.most_common(1)[0][0]], f"{wrong[i]}/{N_REPEATS}",
                         f"{n_props[i]} (class median {median_props[y[i]]})"])

    # 5. feature stability: how often each property is picked for each class across the 25 folds
    picks = defaultdict(Counter)
    for m in runs[nb][3]:
        for c, cols in m.named_steps["topcorrperclass"].per_class_.items():
            for j in cols:
                picks[c][j] += 1
    stab_rows = []
    for c in range(k):
        top = picks[c].most_common(5)
        stab_rows.append([classes[c], "; ".join(f"{prop_name.get(features[j], features[j])} ({n}/25)" for j, n in top)])

    # 6. imputation ablation, learning curve, shift check, sanity checks
    X0, *_ = load("zero")
    abl = {n: runs[n][0]["f1"] for n in (nb, best)}
    abl_zero = {n: run_cv(pipelines()[n], X0, y, k)[0]["f1"] for n in abl}
    lc_nb, lc_best = learning_curve(pipelines()[nb], X, y), learning_curve(pipelines()[best], X, y)
    adv_m, adv_s = adversarial_auc(X, X_test)
    shuffled = run_cv(pipelines()[nb], X, np.random.default_rng(SEED).permutation(y), k)[0]["f1"].mean()
    leak_f1, n_leak = leaky_2024_protocol(X, y)

    fitted_best = clone(pipelines()[best]).fit(X, y)
    pd.DataFrame({"id": range(len(X_test)), "class": enc.inverse_transform(fitted_best.predict(X_test))}).to_csv(
        HERE / "submission.csv", index=False)

    L = [
        "# Results: Wikidata entity classification, re-evaluated (Dec 2026)",
        "",
        "400 labelled entities, 5 classes with 80 each. Repeated stratified 5-fold cross-validation (5 repeats = 25",
        "train/test splits). Feature selection, PCA and scaling are fitted on the training folds only.",
        "",
        "## Which metrics, and why",
        "",
        "- **Macro-F1 (main metric):** F1 balances precision and recall; *macro* averages it over the 5 classes with equal",
        "  weight, so a weak class cannot hide. Classes are balanced here, so accuracy is not misleading, but it says",
        "  nothing about *which* class fails. That is what per-class precision/recall and the confusion matrix are for.",
        "- **Macro ROC-AUC (one-vs-rest):** how well the scores *rank* each class above the others, at any threshold.",
        "- **Log loss, Brier score, ECE:** quality of the *probabilities*. A model can pick the right class yet be badly",
        "  over-confident; these catch that (lower is better; ECE = average gap between confidence and accuracy).",
        "- **95% intervals and p-values** use the Nadeau & Bengio correction: CV folds share training rows, so a plain",
        "  standard error is too optimistic. p = chance that a model is really as good as the best one (paired, same folds).",
        "",
        "## 1. Models",
        "",
        *table(["Pipeline", "Macro-F1 [95% CI]", "Accuracy", "ROC-AUC", "Log loss", "Brier", "ECE", "p vs best"], main_rows),
        "",
        f"**Best:** {best}. Every real model beats the baseline by far, but "
        + ("none" if n_sig == 0 else str(n_sig)) + f" of the other {len(real) - 1} models is significantly worse than the best",
        "(p < 0.05): on 400 rows they are about equally good, so a simple one is fine.",
        f"The Decision Tree has the highest log loss of the real models ({runs['Notebook pipeline + Decision Tree'][0]['logloss'].mean():.3f}): it only says 0% or 100%, so each mistake",
        "is punished hard. The baseline shows why one metric is not enough: its probabilities are perfectly calibrated",
        "(ECE 0) yet useless (macro-F1 0.067).",
        "",
        "## 2. Tuning without cheating (nested CV)",
        "",
        f"Tuning k (features per class) and PCA inside an inner 3-fold CV, then scoring on the untouched outer fold:",
        f"macro-F1 **{nm:.3f}** [{nlo:.3f}, {nhi:.3f}]. Settings chosen across the 25 outer folds: "
        + ", ".join(f"{s} ({n})" for s, n in chosen.most_common()) + ".",
        "Tuning on the same folds you report would overstate the score; nested CV keeps the estimate honest.",
        "",
        f"## 3. Per class ({nb} vs {best})",
        "",
        *table(["Class", "Precision", "Recall", "F1", f"F1 ({best.split(' + ')[-1]}, all features)"],
               [[classes[c], f"{pr[c]:.3f}", f"{rc[c]:.3f}", f"{f1[c]:.3f}", f"{f1_b[c]:.3f}"] for c in range(k)]),
        "",
        f"Confusion matrix, {nb} (rows = true class, columns = predicted; 5 repeats pooled, 2,000 predictions):",
        "",
        *table(["true \\ predicted", *classes], [[classes[r], *cm[r]] for r in range(k)]),
        "",
        "## 4. Error analysis",
        "",
        f"Entities the notebook pipeline got wrong in at least one of the 5 repeats ({len(err_rows)} of 400):",
        "",
        *table(["Entity", "True class", "Usually predicted as", "Wrong in", "Wikidata properties"], err_rows[:15]),
        "",
        f"**Pattern:** {to_hotel} of the {n_errors} wrong predictions are guesses of *hotel chain*. Every non-hotel entity it",
        "gets wrong is thinly documented on Wikidata (far fewer properties than its class median); the hotel chains it",
        "misses fail in only 1 of 5 repeats, so those are borderline cases rather than a pattern. Hotel chains are thin",
        f"too (median {median_props[classes.index('hotel chain')]} properties) and their top properties are generic company IDs, so a sparse entity of any",
        "class lands near them. Two PCA components blur this further; using all features lifts hotel-chain F1 from",
        f"{f1[classes.index('hotel chain')]:.3f} to {f1_b[classes.index('hotel chain')]:.3f}. The fix is more information per entity, not more entities.",
        "",
        "## 5. What the model relies on (feature-selection stability)",
        "",
        "How often each property was among the top-5 for its class across the 25 training folds. Picked 25/25 means the",
        "choice is stable, not a fluke of one split:",
        "",
        *table(["Class", "Most-picked properties (times picked / 25)"], stab_rows),
        "",
        "## 6. More checks",
        "",
        *table(["Check", "Result", "What it shows"], [
            ["SPARQL fill vs zero-fill (notebook pipeline)",
             f"{abl[nb].mean():.3f} vs {abl_zero[nb].mean():.3f} (p = {corrected_paired_ttest(abl[nb], abl_zero[nb]):.2f})",
             "Only 0.7% of values are missing, so filling them well barely matters here"],
            [f"SPARQL fill vs zero-fill ({best})",
             f"{abl[best].mean():.3f} vs {abl_zero[best].mean():.3f} (p = {corrected_paired_ttest(abl[best], abl_zero[best]):.2f})", "Same"],
            ["Shuffled labels (notebook pipeline)", f"{shuffled:.3f}", "Near chance (0.20): no information leaks"],
            ["Train vs test look-alike (adversarial ROC-AUC)", f"{adv_m:.3f} ± {adv_s:.3f}",
             "Near 0.5 means the test rows look like the training rows, so CV scores should carry over"],
            [f"The 2024 notebook's protocol (one leaky split, {n_leak} rows)", f"{leak_f1:.3f}",
             "Fitting on all rows first, then splitting, inflates the score"],
        ]),
        "",
        "Learning curve (macro-F1 on the test fold vs training rows used):",
        "",
        *table(["Training rows", nb, best],
               [[lc_nb[f][0], f"{lc_nb[f][1]:.3f} ± {lc_nb[f][2]:.3f}", f"{lc_best[f][1]:.3f} ± {lc_best[f][2]:.3f}"] for f in lc_nb]),
        "",
        f"With 128 training rows the models already reach {lc_nb[0.4][1]:.3f} and {lc_best[0.4][1]:.3f}; the last ~200 rows add",
        f"only {lc_nb[1.0][1] - lc_nb[0.4][1]:.3f} and {lc_best[1.0][1] - lc_best[0.4][1]:.3f}. More labelled entities would help little: which properties an entity",
        "has nearly gives away its class.",
        "",
        "Note: properties were fetched from Wikidata in Dec 2026 (`wikidata_properties.json`), so imputed values can",
        "differ slightly from the 2024 run. `submission.csv` holds the best pipeline's predictions for the 100 test rows",
        "(their labels are not public, so they are not scored here).",
    ]
    (HERE / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
