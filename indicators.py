import numpy as np
import pandas as pd

from lsm import describe, linear_fit


def add_indicators(sales: pd.DataFrame) -> pd.DataFrame:
    sales = sales.copy()
    sales["revenue"] = sales["qty"] * sales["unit_price"]
    sales["cost"] = sales["qty"] * sales["unit_cost"]
    sales["profit"] = sales["revenue"] - sales["cost"]
    sales["month"] = sales["date"].dt.month
    return sales


def _add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df["margin_pct"] = df["profit"] / df["revenue"] * 100
    df["profitability_pct"] = df["profit"] / df["cost"] * 100
    return df


def describe_sales(sales: pd.DataFrame, parsing: dict) -> dict:
    qty = sales["qty"]
    qty_limit = qty.mean() + 3 * qty.std(ddof=0)
    per_day = sales.groupby("date").size()
    totals = _add_ratios(sales[["revenue", "cost", "profit"]].sum().to_frame().T).iloc[0]
    return {
        "parsing":          parsing,
        "period":           [str(sales["date"].min().date()), str(sales["date"].max().date())],
        "days":             int(sales["date"].nunique()),
        "rows_per_day":     {"mean": round(float(per_day.mean()), 2), "min": int(per_day.min()),
                             "max": int(per_day.max())},
        "stores":           int(sales["store"].nunique()),
        "stores_by_region": sales.groupby("region")["store"].nunique().to_dict(),
        "returns_rows":     int((qty < 0).sum()),
        "loss_rows":        int((sales["unit_price"] < sales["unit_cost"]).sum()),
        "qty_3sigma_limit": round(float(qty_limit), 3),
        "qty_outliers":     int((qty > qty_limit).sum()),
        "fields":           {k: describe(sales[k]) for k in ("qty", "unit_cost", "unit_price")},
        "totals":           {k: round(float(v), 3) for k, v in totals.items()},
    }


def aggregate_monthly(sales: pd.DataFrame) -> pd.DataFrame:
    monthly = sales.groupby("month")[["revenue", "cost", "profit"]].sum().reset_index()
    monthly["rows"] = sales.groupby("month").size().to_numpy()
    monthly["avg_price"] = sales.groupby("month")["unit_price"].mean().to_numpy()
    monthly["avg_cost"] = sales.groupby("month")["unit_cost"].mean().to_numpy()
    loss = sales["unit_price"] < sales["unit_cost"]
    monthly["loss_rows_pct"] = loss.groupby(sales["month"]).mean().to_numpy() * 100
    return _add_ratios(monthly)


def compute_region_kpi(sales: pd.DataFrame) -> pd.DataFrame:
    kpi = sales.groupby("region").agg(stores=("store", "nunique"), rows=("qty", "size"),
                                      revenue=("revenue", "sum"), cost=("cost", "sum"),
                                      profit=("profit", "sum")).reset_index()
    kpi = _add_ratios(kpi)
    kpi["profit_per_store"] = kpi["profit"] / kpi["stores"]
    kpi["profit_share_pct"] = kpi["profit"] / kpi["profit"].sum() * 100
    return kpi.sort_values("profit", ascending=False).reset_index(drop=True)


def aggregate_daily(sales: pd.DataFrame) -> pd.DataFrame:
    return sales.groupby("date")[["revenue", "profit"]].sum().reset_index()


def build_region_dynamics(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pivot = sales.pivot_table(index="month", columns="region", values="profit", aggfunc="sum")
    frames, trends = [], {}
    for region in pivot.columns:
        profit = pivot[region].to_numpy()
        _, slope, r2, fitted = linear_fit(pivot.index.to_numpy(float), profit)
        frames.append(pd.DataFrame({
            "month":  pivot.index,
            "region": region,
            "profit": profit,
            "change": np.concatenate([[np.nan], np.diff(profit)]),
            "trend":  fitted,
        }))
        trends[region] = {
            "mean_profit":     round(float(profit.mean()), 2),
            "slope_per_month": round(slope, 2),
            "slope_pct":       round(slope / float(profit.mean()) * 100, 3),
            "r2":              round(r2, 4),
            "dec_minus_jan":   round(float(profit[-1] - profit[0]), 2),
            "best_month":      int(pivot.index[np.argmax(profit)]),
            "worst_month":     int(pivot.index[np.argmin(profit)]),
        }
    pivot["total"] = pivot.sum(axis=1)
    return pd.concat(frames, ignore_index=True), pivot.reset_index(), trends


def check_consistency(sales: pd.DataFrame, parsing: dict, monthly: pd.DataFrame,
                      kpi: pd.DataFrame, dynamics: pd.DataFrame) -> dict:
    total = float(sales["profit"].sum())
    return {
        "rows_raw":                    parsing["raw_rows"],
        "rows_used_plus_stop":         parsing["rows"] + parsing["stop_rows"],
        "unmapped_rows":               parsing["unmapped_rows"],
        "profit_total":                round(total, 2),
        "monthly_sum_abs_diff":        round(abs(float(monthly["profit"].sum()) - total), 6),
        "region_sum_abs_diff":         round(abs(float(kpi["profit"].sum()) - total), 6),
        "region_month_sum_abs_diff":   round(abs(float(dynamics["profit"].sum()) - total), 6),
        "revenue_minus_cost_abs_diff": round(abs(float(sales["revenue"].sum() - sales["cost"].sum())
                                                 - total), 6),
    }
