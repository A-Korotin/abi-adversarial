"""Observed discrete trajectories and censor-aware summaries."""
import numpy as np


def summarize(market, sold_at, sale_price, start_price, sold_history):
    sold = sold_at >= 0
    # zero-based week t means transaction at the end of week t+1
    exposure = np.where(sold, sold_at+1, market.T)
    area_sold = market.area[sold].sum()
    return dict(sold_share=float(sold.mean()), revenue=float(np.dot(sale_price[sold], market.area[sold])),
        mean_price_m2=float(np.dot(sale_price[sold], market.area[sold])/area_sold) if area_sold else 0.,
        mean_exposure=float(exposure.mean()),
        median_exposure=float(np.median(exposure)),
        mean_time_sold=float(exposure[sold].mean()) if sold.any() else None,
        mean_discount=float(np.mean(1-sale_price[sold]/start_price[sold])) if sold.any() else None,
        sold_history=np.asarray(sold_history), sold_at=sold_at, sale_price=sale_price)
