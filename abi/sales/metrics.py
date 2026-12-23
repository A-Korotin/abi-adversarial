"""Observed discrete trajectories and censor-aware summaries."""

import numpy as np

from .config import Market


def summarize(
    market: Market,
    sold_at: np.ndarray,
    sale_price: np.ndarray,
    start_price: np.ndarray,
    sold_history: np.ndarray | list[float],
    *, listing_week: np.ndarray | None = None,
) -> dict:
    """Censor at T; exposure starts at listing_week (default zero). Revenue is total currency."""
    sold = sold_at >= 0
    # zero-based week t means transaction at the end of week t+1
    exposure = np.where(sold, sold_at + 1, market.T)
    if listing_week is not None:
        exposure = exposure - listing_week
    area_sold = market.area[sold].sum()
    revenue = float(np.dot(sale_price[sold], market.area[sold]))
    return {
        "sold_share": float(sold.mean()),
        "revenue": revenue,
        "mean_price_m2": float(revenue / area_sold) if area_sold else 0.0,
        "mean_exposure": float(exposure.mean()),
        "median_exposure": float(np.median(exposure)),
        "mean_time_sold": float(exposure[sold].mean()) if sold.any() else None,
        "mean_discount": float(np.mean(1 - sale_price[sold] / start_price[sold]))
        if sold.any()
        else None,
        "sold_history": np.asarray(sold_history),
        "sold_at": sold_at,
        "sale_price": sale_price,
        # Initial listing metadata for segment-level calibration observations.
        "property_area": market.area.copy(),
        "property_location": market.location.copy(),
        "start_price_m2": np.asarray(start_price).copy(),
    }
