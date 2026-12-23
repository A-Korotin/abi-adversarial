"""Generate a small, reproducible synthetic history (not evidence of validity)."""
import csv
from datetime import date
from pathlib import Path

import numpy as np

from ..config import BuyerPopulation
from ..simulate import simulate
from .data import History, Listing, WEEK, Sale


def _write(root, name, headers, rows):
    with (root / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def generate_example(directory, seed=17):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = date(2026, 1, 5)
    weeks = {start + t * WEEK: (1200 + 5 * t, 1.0, 1.0) for t in range(24)}
    listings, prices = {}, {}
    for j in range(40):
        uid = f"unit-{j:03}"
        launch = (-2, 0, 5, 12)[j // 10]
        listed = start + launch * WEEK
        area = round(float(rng.uniform(35, 85)), 2)
        location = round(float(rng.uniform(.35, .95)), 3)
        listings[uid] = Listing(uid, area, location, listed)
        initial = round(float(rng.uniform(1100, 1500)), 2)
        prices[uid] = tuple((start + t * WEEK, round(initial * (.985 ** k), 2))
                            for k, t in enumerate(range(launch, 24, 4)))
    comp = np.array([[1050., 45., .45], [1250., 60., .65], [1500., 75., .85]])
    sizes = np.array([3., 2., 1.])
    history = History(listings, prices, weeks, comp, sizes, dict.fromkeys(listings))
    # The synthetic reference trajectory uses the same kernel and known policy;
    # this tests integration, not economic fit. Keep scheduled prices for the
    # entire observation horizon independent of the sampled sale dates.
    window = history.window(start, start + 24 * WEEK, population=BuyerPopulation())
    simulation = simulate(window.market, policy=window.policy,
                          listing_week=window.listing_week, seed=seed)
    sales = {}
    for i, uid in enumerate(window.unit_ids):
        t = simulation["sold_at"][i]
        sales[uid] = Sale(window.weeks[t], float(simulation["sale_price"][i]
                                                * window.market.area[i])) if t >= 0 else None
    _write(root, "listings.csv", ("unit_id", "area_m2", "location", "listed_week"),
           [(x.unit_id, x.area, x.location, x.listed_week) for x in listings.values()])
    _write(root, "prices.csv", ("unit_id", "week", "price_m2"),
           [(uid, w, p) for uid, quotes in prices.items() for w, p in quotes])
    _write(root, "market.csv", ("week", "index_m2", "arrival_multiplier", "budget_multiplier"),
           [(w, *v) for w, v in weeks.items()])
    _write(root, "competitors.csv", ("price_m2", "area_m2", "location", "size"),
           [(*row, size) for row, size in zip(comp, sizes)])
    _write(root, "outcomes.csv", ("unit_id", "status", "sold_week", "amount"),
           [(uid, "sold", sale.week, sale.amount) if sale else (uid, "unsold", "", "")
            for uid, sale in sales.items()])
    return start, start + 12 * WEEK, start + 24 * WEEK
