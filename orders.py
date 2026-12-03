import numpy as np
import pandas as pd

from lsm import linear_fit

GROUP_COLUMNS = ("region", "category", "salesperson", "payment", "shipper")


def _group_kpi(orders: pd.DataFrame, column: str) -> dict:
    grouped = orders.groupby(column).agg(orders=("order_id", "size"), qty=("qty", "sum"),
                                         revenue=("revenue", "sum"))
    grouped["share_pct"] = grouped["revenue"] / grouped["revenue"].sum() * 100
    grouped = grouped.sort_values("revenue", ascending=False)
    return {name: {"orders": int(n), "qty": int(qty), "revenue": round(float(revenue), 2),
                   "share_pct": round(float(share), 2)}
            for name, n, qty, revenue, share in grouped.itertuples()}


def summarize_orders(orders: pd.DataFrame) -> dict:
    revenue = orders["revenue"]
    fee_ratio = orders["fee"] / revenue * 100
    lag = (orders["shipped_date"] - orders["order_date"]).dt.days
    return {
        "orders":            len(orders),
        "period":            [str(orders["order_date"].min().date()),
                              str(orders["order_date"].max().date())],
        "order_days":        int(orders["order_date"].nunique()),
        "revenue_check_max": round(float((orders["unit_price"] * orders["qty"] - revenue).abs().max()), 6),
        "ship_lag_days":     sorted(int(v) for v in lag.unique()),
        "revenue_total":     round(float(revenue.sum()), 2),
        "qty_total":         int(orders["qty"].sum()),
        "fee_total":         round(float(orders["fee"].sum()), 2),
        "revenue_order":     {"mean": round(float(revenue.mean()), 2),
                              "median": round(float(revenue.median()), 2),
                              "std": round(float(revenue.std(ddof=0)), 2),
                              "min": round(float(revenue.min()), 2),
                              "max": round(float(revenue.max()), 2)},
        "fee_ratio_pct":     {"mean": round(float(fee_ratio.mean()), 3),
                              "min": round(float(fee_ratio.min()), 3),
                              "max": round(float(fee_ratio.max()), 3)},
        "groups":            {column: _group_kpi(orders, column) for column in GROUP_COLUMNS},
    }


def aggregate_orders_daily(orders: pd.DataFrame, month_days: int) -> tuple[pd.DataFrame, dict]:
    by_day = orders.groupby(orders["order_date"].dt.day).agg(orders=("order_id", "size"),
                                                             revenue=("revenue", "sum"))
    daily = by_day.reindex(range(1, month_days + 1), fill_value=0).rename_axis("day").reset_index()
    daily["cumulative"] = daily["revenue"].cumsum()
    intercept, slope, r2, fitted = linear_fit(daily["day"].to_numpy(float),
                                              daily["cumulative"].to_numpy(float))
    daily["trend"] = fitted
    trend = {"intercept": round(intercept, 2), "slope_per_day": round(slope, 2), "r2": round(r2, 4),
             "days": month_days, "trend_end": round(float(fitted[-1]), 2)}
    return daily, trend


def fit_fee_model(orders: pd.DataFrame) -> tuple[dict, np.ndarray]:
    intercept, slope, r2, fitted = linear_fit(orders["revenue"].to_numpy(float),
                                              orders["fee"].to_numpy(float))
    residuals = orders["fee"].to_numpy() - fitted
    model = {"b0": round(intercept, 4), "b1": round(slope, 6), "r2": round(r2, 6),
             "residual_std": round(float(residuals.std()), 4),
             "residual_max": round(float(np.abs(residuals).max()), 4)}
    return model, fitted
