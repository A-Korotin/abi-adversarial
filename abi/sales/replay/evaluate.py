"""Replicated predictions and evaluation on a fixed, observable history."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..simulate import simulate
from .data import ObservedSales, ReplayWindow

METRICS = ("weekly_sales", "cumulative_sales", "weekly_revenue",
           "cumulative_revenue", "remaining", "exposure_survival")


def exposure_survival(sold_at, listing_week, horizon):
    """Kaplan–Meier by duration since entry to this observation window.

    Previously listed units contribute residual exposure (from start), not
    their unobserved lifetime. Late entrants are right-censored at the end.
    An event in week t occurs at its end, before censoring at that endpoint.
    Return survival and support; beyond the last observed duration, omit.
    """
    entry = np.maximum(0, listing_week)
    event = sold_at >= 0
    duration = np.where(event, sold_at + 1, horizon) - entry
    ages = np.arange(1, horizon + 1)
    risk = np.array([(duration >= age).sum() for age in ages])
    events = np.array([((duration == age) & event).sum() for age in ages])
    survival = np.cumprod(1 - np.divide(events, risk, out=np.zeros(horizon), where=risk > 0))
    return np.where((risk > 0) | (survival == 0), survival, np.nan), risk


def trajectory(window: ReplayWindow, sold_at, amount):
    """Aggregate only units in the same start-of-window risk set and releases."""
    t = window.market.T
    sold = sold_at >= 0
    counts = np.bincount(sold_at[sold], minlength=t).astype(float)
    revenue = np.bincount(sold_at[sold], weights=amount[sold], minlength=t)
    cumulative = counts.cumsum()
    offered = (window.listing_week[None, :] <= np.arange(t)[:, None]).sum(axis=1)
    survival, risk = exposure_survival(sold_at, window.listing_week, t)
    return {
        "weekly_sales": counts, "cumulative_sales": cumulative,
        "weekly_revenue": revenue, "cumulative_revenue": revenue.cumsum(),
        "remaining": offered - cumulative, "exposure_survival": survival,
        "exposure_at_risk": risk, "listed_cumulative": offered,
    }


def predict(window: ReplayWindow, seeds):
    """Run without an ObservedSales object; fixed, independent RNG replicates."""
    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide at least two distinct nonnegative seeds")
    results = []
    for seed in seeds:
        r = simulate(window.market, seed=seed, policy=window.policy,
                     listing_week=window.listing_week)
        results.append(trajectory(window, r["sold_at"], r["sale_price"] * window.market.area))
    return {key: np.stack([r[key] for r in results]) for key in results[0]}


def compare(window: ReplayWindow, prediction, observed: ObservedSales):
    actual = trajectory(window, observed.sold_at, observed.amount)
    rows, errors = {}, {}
    for key in METRICS:
        values = prediction[key]
        # Never extrapolate survival beyond support. Require all replicates and
        # the actual data to have support in a duration bin for scoring.
        valid = np.isfinite(values).all(axis=0) & np.isfinite(actual[key])
        mean, lo, hi = (np.full(window.market.T, np.nan) for _ in range(3))
        mean[valid] = values[:, valid].mean(axis=0)
        lo[valid], hi[valid] = np.quantile(values[:, valid], [.05, .95], axis=0)
        delta = mean[valid] - actual[key][valid]
        errors[key] = {
            "scored_bins": int(valid.sum()),
            "mae": float(np.abs(delta).mean()) if len(delta) else None,
            "rmse": float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
            "coverage90": float(((actual[key][valid] >= lo[valid])
                                 & (actual[key][valid] <= hi[valid])).mean()) if len(delta) else None,
        }
        rows[key] = (actual[key], mean, lo, hi)
    return rows, errors, actual


def write_report(directory, window, seeds, prediction, observed):
    """Write machine-readable aggregates, errors and a plot (90% simulation bands)."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    rows, errors, actual = compare(window, prediction, observed)
    metadata = {
        "start": window.weeks[0].isoformat(), "last_week": window.weeks[-1].isoformat(),
        "units": window.market.N, "opening_inventory": int((window.listing_week <= 0).sum()),
        "seeds": list(seeds), "population": asdict(window.market.population),
        "prospect": asdict(window.market.prospect), "errors": errors,
        "interval": "Empirical 5th–95th percentiles across stochastic replicates",
        "exposure": "Residual duration from window entry; right-censored at window end",
    }
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    with (out / "weekly.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        keys = METRICS[:-1]
        w.writerow(["week", "listed_cumulative", *[f"{k}_{s}" for k in keys
                      for s in ("actual", "mean", "p05", "p95")]])
        for t, week in enumerate(window.weeks):
            w.writerow([week.isoformat(), actual["listed_cumulative"][t],
                        *[v[t] for key in keys for v in rows[key]]])
    with (out / "exposure.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(["duration_weeks", "actual_at_risk", "min_simulated_at_risk",
                    "actual_survival", "mean", "p05", "p95"])
        for t in range(window.market.T):
            w.writerow([t + 1, actual["exposure_at_risk"][t],
                        prediction["exposure_at_risk"][:, t].min(),
                        *[v[t] if np.isfinite(v[t]) else "" for v in rows["exposure_survival"]]])
    # Keep unit-level exposure and event flags so a different survival estimator
    # (e.g. delayed entry for full listing age) can be used without guessing censoring.
    with (out / "observed_units.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file)
        w.writerow(["unit_id", "listing_week_relative", "entry_week_relative", "duration_weeks",
                    "event", "listing_age_at_end_weeks", "amount"])
        for i, uid in enumerate(window.unit_ids):
            event = observed.sold_at[i] >= 0
            stop = observed.sold_at[i] + 1 if event else window.market.T
            w.writerow([uid, window.listing_week[i], max(0, window.listing_week[i]),
                        stop - max(0, window.listing_week[i]), int(event),
                        stop - window.listing_week[i], observed.amount[i]])
    plot(out, rows)
    return metadata


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    labels = ("Weekly sales", "Cumulative sales", "Weekly revenue",
              "Cumulative revenue", "Remaining listings", "Residual exposure survival")
    for ax, key, label in zip(axes.flat, METRICS, labels):
        actual, mean, lo, hi = rows[key]
        x = np.arange(1, len(actual) + 1)
        ax.fill_between(x, lo, hi, color="#3579b5", alpha=.22, label="90% simulation band")
        ax.plot(x, mean, color="#3579b5", label="Simulation mean")
        ax.plot(x, actual, color="#d77620", label="Observed")
        ax.set_title(label)
        ax.set_xlabel("Duration (weeks)" if key == "exposure_survival" else "Window week")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "comparison.png", dpi=150)
    fig.savefig(out / "comparison.svg")
    plt.close(fig)
