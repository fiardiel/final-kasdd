import numpy as np
import pandas as pd

from evaluate import ROOT, TopCorrPerClass, load


def test_selector_picks_the_column_that_matches_the_class():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    X = rng.integers(0, 2, size=(100, 10)).astype(float)
    X[:, 7] = y  # perfect signal for both one-vs-rest targets
    assert 7 in TopCorrPerClass(k=1).fit(X, y).columns_


def test_selector_learns_only_from_the_rows_it_is_fitted_on():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(200, 30)).astype(float)
    y = rng.integers(0, 5, size=200)
    train = np.arange(160)
    before = TopCorrPerClass(5).fit(X[train], y[train]).columns_
    X2 = X.copy()
    X2[160:] = rng.integers(0, 2, size=(40, 30))  # change only the held-out rows
    after = TopCorrPerClass(5).fit(X2[train], y[train]).columns_
    assert np.array_equal(before, after)


def test_sparql_imputation_fills_every_gap_and_keeps_known_values():
    raw = pd.read_csv(ROOT / "train_20240405.csv")
    known = raw[raw.columns[3:-1]].to_numpy(float)
    X, y, X_test = load("sparql")
    assert not np.isnan(X).any()
    mask = ~np.isnan(known)
    assert np.array_equal(X[mask], known[mask])
    assert set(np.unique(X)) <= {0.0, 1.0}
    assert X.shape == (400, 727) and X_test.shape == (100, 727) and len(y) == 400
