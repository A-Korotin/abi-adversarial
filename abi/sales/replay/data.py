"""CSV contract and chronological input/target separation for weekly replay."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ..config import BuyerPopulation, Market, ProspectParams

WEEK = timedelta(days=7)


def parse_week(value: str) -> date:
    day = date.fromisoformat(value)
    if day.weekday() != 0:
        raise ValueError(f"{value}: expected Monday (weekly period label)")
    return day


def _positive(value: str) -> float:
    x = float(value)
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"Expected positive finite number: {value!r}")
    return x


def _rows(path: Path, fields: tuple[str, ...]):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or set(reader.fieldnames) != set(fields) or len(reader.fieldnames) != len(fields):
            raise ValueError(f"{path.name}: expected columns {fields}")
        for i, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path.name}:{i}: wrong number of columns")
            yield {k: v.strip() for k, v in row.items()}


@dataclass(frozen=True)
class Listing:
    unit_id: str
    area: float
    location: float
    listed_week: date


@dataclass(frozen=True)
class Sale:
    """Recorded total transaction amount; never used as an asking price."""
    week: date
    amount: float


@dataclass(frozen=True)
class HistoricalPricePolicy:
    """Dense, immutable last-known asking prices; shape (T,N)."""
    schedule: np.ndarray

    def __post_init__(self):
        a = np.array(self.schedule, dtype=float, copy=True)
        if a.ndim != 2 or not a.size or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError("Historical prices must be a positive finite (T,N) matrix")
        a.setflags(write=False)
        object.__setattr__(self, "schedule", a)

    def unit_prices(self, market, week, unsold_share, age):
        if self.schedule.shape != (market.T, market.N):
            raise ValueError("Historical price shape does not match market")
        return self.schedule[week]


@dataclass(frozen=True)
class ReplayWindow:
    """Inputs only; no observed transactions at or after start."""
    market: Market
    policy: HistoricalPricePolicy
    unit_ids: tuple[str, ...]
    weeks: tuple[date, ...]
    listing_week: np.ndarray

    def __post_init__(self):
        a = np.array(self.listing_week, dtype=int, copy=True)
        a.setflags(write=False)
        object.__setattr__(self, "listing_week", a)


@dataclass(frozen=True)
class ObservedSales:
    sold_at: np.ndarray
    amount: np.ndarray


@dataclass(frozen=True)
class History:
    listings: dict[str, Listing]
    prices: dict[str, tuple[tuple[date, float], ...]]
    weeks: dict[date, tuple[float, float, float]]
    competitors: np.ndarray
    competitor_sizes: np.ndarray
    sales: dict[str, Sale | None]

    def window(
        self, start: date, end: date, *, population: BuyerPopulation | None = None,
        prospect: ProspectParams | None = None,
    ) -> ReplayWindow:
        """Half-open [start,end); use only transactions strictly before start.

        For each listed unit, use the latest quote at or before each week.
        Missing quotes after a recorded sale are treated exactly like any
        other missing update: carry forward the last known asking price.
        """
        if start >= end or start.weekday() or end.weekday():
            raise ValueError("Expected ordered Monday boundaries")
        weeks = tuple(start + i * WEEK for i in range((end - start).days // 7))
        if any(w not in self.weeks for w in weeks):
            raise ValueError("Replay window is outside the continuous market history")
        listings = tuple(
            x for x in self.listings.values()
            if x.listed_week < end and not (
                self.sales[x.unit_id] is not None and self.sales[x.unit_id].week < start
            )
        )
        if not listings:
            raise ValueError("Replay window contains no available or newly listed units")
        index, arrival, budget = np.asarray([self.weeks[w] for w in weeks]).T
        listing_week = np.array([(x.listed_week - start).days // 7 for x in listings])
        # Placeholder before release: unused by the kernel, never filled with
        # a future quote. The market index is known in the chosen replay week.
        schedule = np.broadcast_to(index[:, None], (len(weeks), len(listings))).copy()
        for j, x in enumerate(listings):
            quotes = self.prices[x.unit_id]
            k = 0
            last = None
            for t, week in enumerate(weeks):
                while k < len(quotes) and quotes[k][0] <= week:
                    last = quotes[k][1]
                    k += 1
                if week >= x.listed_week:
                    if last is None:
                        raise ValueError(f"{x.unit_id}: no asking price as of {week}")
                    schedule[t, j] = last
        # Competitor quotes refer to the first dataset week. Rebase for
        # validation windows so step() preserves the same absolute path.
        competitors = self.competitors.copy()
        competitors[:, 0] *= index[0] / self.weeks[min(self.weeks)][0]
        market = Market(
            area=[x.area for x in listings], location=[x.location for x in listings],
            index=index, competitors=competitors, competitor_sizes=self.competitor_sizes,
            population=population or BuyerPopulation(), prospect=prospect or ProspectParams(),
            arrival_multiplier=arrival, budget_multiplier=budget,
        )
        return ReplayWindow(market, HistoricalPricePolicy(schedule),
                            tuple(x.unit_id for x in listings), weeks, listing_week)

    def observed(self, window: ReplayWindow) -> ObservedSales:
        """Read evaluation targets separately, censoring sales beyond the window."""
        start, end = window.weeks[0], window.weeks[-1] + WEEK
        sold_at = np.full(window.market.N, -1, dtype=int)
        amount = np.zeros(window.market.N)
        for i, unit_id in enumerate(window.unit_ids):
            sale = self.sales[unit_id]
            if sale is not None and start <= sale.week < end:
                sold_at[i] = (sale.week - start).days // 7
                amount[i] = sale.amount
        return ObservedSales(sold_at, amount)


def load_history(directory: str | Path) -> History:
    """Read five normalized CSVs; fail on inconsistent IDs/dates/units."""
    root = Path(directory)
    listings = {}
    for r in _rows(root / "listings.csv", ("unit_id", "area_m2", "location", "listed_week")):
        uid = r["unit_id"]
        if not uid or uid in listings:
            raise ValueError(f"Empty or duplicate unit_id: {uid!r}")
        listings[uid] = Listing(uid, _positive(r["area_m2"]), _positive(r["location"]),
                                parse_week(r["listed_week"]))
    if not listings:
        raise ValueError("Empty listings")
    # Canonical ordering for reproducible simulation independent of CSV row order.
    listings = dict(sorted(listings.items()))
    weeks = {}
    fields = ("week", "index_m2", "arrival_multiplier", "budget_multiplier")
    for r in _rows(root / "market.csv", fields):
        week = parse_week(r["week"])
        if week in weeks:
            raise ValueError(f"Duplicate market week: {week}")
        weeks[week] = tuple(_positive(r[key]) for key in fields[1:])
    if not weeks or any(b - a != WEEK for a, b in zip(sorted(weeks), sorted(weeks)[1:])):
        raise ValueError("Market weeks must be nonempty and continuous")
    if any(x.listed_week > max(weeks) for x in listings.values()):
        raise ValueError("Listing beyond observed market horizon")
    prices = {uid: {} for uid in listings}
    for r in _rows(root / "prices.csv", ("unit_id", "week", "price_m2")):
        uid, week = r["unit_id"], parse_week(r["week"])
        if uid not in listings:
            raise ValueError(f"Unknown price unit_id: {uid}")
        if week < listings[uid].listed_week or week > max(weeks) or week in prices[uid]:
            raise ValueError(f"{uid}: duplicate or out-of-range price week {week}")
        prices[uid][week] = _positive(r["price_m2"])
    for uid, quotes in prices.items():
        first = max(listings[uid].listed_week, min(weeks))
        if not quotes or min(quotes) > first:
            raise ValueError(f"{uid}: no asking price as of initial observed listing week")
    sales = {}
    for r in _rows(root / "outcomes.csv", ("unit_id", "status", "sold_week", "amount")):
        uid = r["unit_id"]
        if uid not in listings or uid in sales:
            raise ValueError(f"Unknown or duplicate outcome unit_id: {uid}")
        if r["status"] == "sold":
            week = parse_week(r["sold_week"])
            if not listings[uid].listed_week <= week <= max(weeks):
                raise ValueError(f"{uid}: transaction outside listing / observation period")
            sales[uid] = Sale(week, _positive(r["amount"]))
        elif r["status"] == "unsold" and not r["sold_week"] and not r["amount"]:
            sales[uid] = None
        else:
            raise ValueError(f"{uid}: expected sold with date & amount or unsold with empty values")
    if sales.keys() != listings.keys():
        raise ValueError("Expected one outcome row per unit (including unsold)")
    comp = []
    for r in _rows(root / "competitors.csv", ("price_m2", "area_m2", "location", "size")):
        comp.append([_positive(r[k]) for k in ("price_m2", "area_m2", "location", "size")])
    comp = np.asarray(comp, dtype=float).reshape(-1, 4)
    return History(listings, {u: tuple(sorted(p.items())) for u, p in prices.items()},
                   weeks, comp[:, :3], comp[:, 3], sales)
