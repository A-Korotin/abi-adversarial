"""Contract, dynamic availability, censoring and leakage regressions."""
from dataclasses import replace
import csv
import json

import numpy as np
import pytest

from abi.sales import BuyerPopulation, ParametricPolicy, PolicyParameters, simulate, synthetic_market
from abi.sales.replay.data import HistoricalPricePolicy, Sale, WEEK, load_history
from abi.sales.replay.evaluate import compare, exposure_survival, predict, trajectory
from abi.sales.replay.example import generate_example
from abi.sales.replay.__main__ import main


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "history"
    start, split, end = generate_example(root)
    return root, start, split, end


def test_parametric_policy_matches_existing_api():
    market = synthetic_market(8, 6, 13)
    theta = PolicyParameters(.3, .2, -.5, -1, -3)
    a = simulate(market, theta.to_vector(), seed=4)
    b = simulate(market, policy=ParametricPolicy(theta), seed=4,
                 listing_week=np.zeros(market.N, dtype=int))
    for k in ("sold_at", "sale_price", "flows", "sold_history"):
        np.testing.assert_array_equal(a[k], b[k])
    with pytest.raises(ValueError, match="either"):
        simulate(market, theta.to_vector(), policy=ParametricPolicy(theta))


def test_release_mask_and_price_path():
    population = BuyerPopulation(arrivals=100, budget_median=1000000, budget_log_std=0,
                                 wait_utility=-100, segment_tolerance=2)
    market = replace(synthetic_market(3, 5, population=population),
                     competitors=np.empty((0, 3)), competitor_sizes=np.empty(0))
    schedule = HistoricalPricePolicy(np.array([[1000, 2000, 3000],
                                               [1100, 2100, 3100],
                                               [1200, 2200, 3200],
                                               [1300, 2300, 3300],
                                               [1400, 2400, 3400]]))
    r = simulate(market, policy=schedule, listing_week=np.array([1, 3, 4]))
    np.testing.assert_array_equal(r["sold_at"], [1, 3, 4])
    np.testing.assert_array_equal(r["sale_price"], [1100, 2300, 3400])
    np.testing.assert_array_equal(r["start_price_m2"], r["sale_price"])
    np.testing.assert_array_equal(r["flows"][:, 0], [0, 1, 0, 1, 1])
    assert r["mean_exposure"] == 1
    assert r["mean_discount"] == 0
    with pytest.raises(ValueError, match="integer"):
        simulate(market, policy=schedule, listing_week=np.array([0, 2, 5]))
    with pytest.raises(ValueError, match="shape"):
        simulate(market, policy=HistoricalPricePolicy(np.ones((5, 2))))


def test_price_forward_fill_without_sale_amount_or_future_quotes(example):
    root, start, split, end = example
    h = load_history(root)
    uid = next(x for x in h.listings if h.listings[x].listed_week == split)
    # First quote on release, next quote two weeks later, no later quotes.
    history = replace(h, prices={**h.prices, uid: ((split, 1000.), (split + 2 * WEEK, 1400.))},
                      sales={**h.sales, uid: Sale(split, 99999999.)})
    w = history.window(split - WEEK, end)
    i = w.unit_ids.index(uid)
    assert w.policy.schedule[0, i] == w.market.index[0]  # unused, not backfilled
    np.testing.assert_array_equal(w.policy.schedule[1:5, i], [1000, 1000, 1400, 1400])
    assert w.policy.schedule[-1, i] == 1400
    observed = history.observed(w)
    assert observed.sold_at[i] == 1
    assert observed.amount[i] == 99999999


def test_chronological_split_no_future_outcome_leakage(example):
    root, start, split, end = example
    history = load_history(root)
    calibration = history.window(start, split)
    validation = history.window(split, end)
    before = {uid for uid, sale in history.sales.items() if sale and sale.week < split}
    assert before
    assert not before.intersection(validation.unit_ids)
    assert all(history.listings[uid].listed_week < split for uid in calibration.unit_ids)
    # Change every outcome on/after split; this must not alter either input
    # window, predictions, or the calibration targets.
    changed = replace(history, sales={
        uid: sale if uid in before else Sale(max(split, history.listings[uid].listed_week), 123456.)
        for uid, sale in history.sales.items()
    })
    for old, new in ((calibration, changed.window(start, split)),
                     (validation, changed.window(split, end))):
        assert old.unit_ids == new.unit_ids
        np.testing.assert_array_equal(old.listing_week, new.listing_week)
        np.testing.assert_array_equal(old.policy.schedule, new.policy.schedule)
        for key in ("index", "area", "location", "competitors", "competitor_sizes"):
            np.testing.assert_array_equal(getattr(old.market, key), getattr(new.market, key))
        a, b = predict(old, [5, 6]), predict(new, [5, 6])
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(history.observed(calibration).sold_at,
                                  changed.observed(calibration).sold_at)
    np.testing.assert_array_equal(history.observed(calibration).amount,
                                  changed.observed(calibration).amount)
    assert not np.array_equal(history.observed(validation).amount,
                              changed.observed(validation).amount)
    # Rival index path remains on the original currency scale.
    np.testing.assert_allclose(validation.market.competitors[:, 0],
                               history.competitors[:, 0] * validation.market.index[0]
                               / calibration.market.index[0])


def test_exposure_censoring_and_trajectory():
    # 3 listings: already listed, listed week 0, listed week 2.
    # first sells end of week 1; other two censored end of week 3.
    survival, risk = exposure_survival(np.array([0, -1, -1]), np.array([-3, 0, 2]), 3)
    np.testing.assert_array_equal(risk, [3, 1, 1])
    np.testing.assert_allclose(survival, [2/3, 2/3, 2/3])
    # If all sell, the zero survival remains known at later times.
    survival, risk = exposure_survival(np.array([0, 0]), np.zeros(2, int), 3)
    np.testing.assert_array_equal(survival, [0, 0, 0])
    np.testing.assert_array_equal(risk, [2, 0, 0])


def test_aggregation_and_errors(example):
    root, start, split, end = example
    h = load_history(root)
    w = h.window(split, end)
    actual = h.observed(w)
    a = trajectory(w, actual.sold_at, actual.amount)
    assert a["weekly_sales"].sum() == (actual.sold_at >= 0).sum()
    assert a["cumulative_revenue"][-1] == pytest.approx(actual.amount.sum())
    np.testing.assert_array_equal(a["remaining"], a["listed_cumulative"] - a["cumulative_sales"])
    prediction = predict(w, [8, 9, 10])
    _, errors, _ = compare(w, prediction, actual)
    assert errors["weekly_sales"]["scored_bins"] == w.market.T
    assert 0 <= errors["weekly_sales"]["coverage90"] <= 1
    with pytest.raises(ValueError, match="distinct"):
        predict(w, [8, 8])


@pytest.mark.parametrize("file,edit,match", [
    ("listings.csv", lambda rows: rows + [rows[1]], "duplicate"),
    ("prices.csv", lambda rows: rows[:1] + [r for r in rows[1:] if r[0] != rows[1][0]], "no asking price"),
    ("prices.csv", lambda rows: rows + [["unknown", "2026-01-05", "100"]], "Unknown price"),
    ("prices.csv", lambda rows: rows + [rows[1]], "duplicate"),
    ("market.csv", lambda rows: rows[:2] + rows[3:], "continuous"),
    ("outcomes.csv", lambda rows: rows[:-1], "one outcome"),
    ("outcomes.csv", lambda rows: rows + [rows[1]], "duplicate outcome"),
    ("outcomes.csv", lambda rows: [rows[0], [rows[1][0], "sold", "2025-01-06", "1000"], *rows[2:]], "outside"),
])
def test_bad_csv_rejected(example, file, edit, match):
    root, *_ = example
    path = root / file
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(edit(rows))
    with pytest.raises(ValueError, match=match):
        load_history(root)


def test_cli_separate_periods(example, tmp_path, monkeypatch):
    root, start, split, end = example
    output = tmp_path / "report"
    args = ["replay", "run", str(root), "--start", str(start), "--split", str(split),
            "--end", str(end), "--output", str(output), "--replicates", "3"]
    monkeypatch.setattr("sys.argv", args)
    main()
    assert not (output / "validation").exists()
    monkeypatch.setattr("sys.argv", args + ["--period", "validation"])
    main()
    reports = []
    for period in ("calibration", "validation"):
        folder = output / period
        reports.append(json.loads((folder / "metrics.json").read_text()))
        for file in ("weekly.csv", "exposure.csv", "observed_units.csv", "comparison.png", "comparison.svg"):
            assert (folder / file).stat().st_size > 0
    assert reports[0]["seeds"] == [100, 101, 102]
    assert reports[1]["seeds"] == [103, 104, 105]
