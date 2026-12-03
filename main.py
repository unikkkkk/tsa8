import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    HIST_BINS, LSM_DEGREES, MONTH_NAMES, ORDERS_MONTH_DAYS, OUTPUT_DIR, OUTPUT_FILES,
    PROFIT_HIST_RANGE, SEED, VERIFY_COEFFS, VERIFY_SIGMA,
)
from indicators import (
    add_indicators, aggregate_daily, aggregate_monthly, build_region_dynamics, check_consistency,
    compute_region_kpi, describe_sales,
)
from loader import load_orders, load_sales
from lsm import select_degree, verify_lsm
from orders import aggregate_orders_daily, fit_fee_model, summarize_orders

REGION_COLORS = ["#3a7bd5", "#e53935", "#4caf50", "#ff9800", "#8e24aa"]


def _save_json(payload: dict, key: str) -> None:
    OUTPUT_FILES[key].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _save_csv(df: pd.DataFrame, key: str) -> None:
    df.to_csv(str(OUTPUT_FILES[key]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]} ({len(df)} rows)")


def _save_plot(fig: plt.Figure, key: str) -> None:
    fig.tight_layout()
    fig.savefig(str(OUTPUT_FILES[key]), dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _thousands(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float) / 1000


def _plot_daily(daily: pd.DataFrame, sales: pd.DataFrame) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8))
    top.plot(daily["date"], _thousands(daily["revenue"]), color="#9e9e9e", linewidth=0.8, label="виручка")
    top.plot(daily["date"], _thousands(daily["profit"]), color="#3a7bd5", linewidth=0.8, label="прибуток")
    top.set_title("Добові виручка і прибуток мережі, 2021 рік")
    top.set_xlabel("дата"); top.set_ylabel("тис. грн"); top.legend()
    low, high = PROFIT_HIST_RANGE
    bottom.hist(sales["profit"], bins=HIST_BINS, range=PROFIT_HIST_RANGE, color="#3a7bd5", alpha=0.7)
    bottom.set_title(f"Розподіл прибутку окремого продажу (діапазон від {low} до {high} грн)")
    bottom.set_xlabel("прибуток продажу, грн"); bottom.set_ylabel("кількість продажів")
    _save_plot(fig, "daily_chart")


def _plot_monthly(monthly: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(monthly))
    ax.bar(x - 0.2, _thousands(monthly["revenue"]), width=0.4, color="#9e9e9e", label="виручка")
    ax.bar(x + 0.2, _thousands(monthly["profit"]), width=0.4, color="#3a7bd5", label="прибуток")
    ax.set_xticks(x, [MONTH_NAMES[m - 1] for m in monthly["month"]])
    ax.set_xlabel("місяць 2021 року"); ax.set_ylabel("тис. грн")
    margin = ax.twinx()
    margin.plot(x, monthly["margin_pct"], color="#e53935", marker="o", label="маржа, %")
    margin.set_ylabel("маржа, %")
    margin.set_ylim(monthly["margin_pct"].min() * 1.3, monthly["margin_pct"].max() * 1.3)
    handles = ax.get_legend_handles_labels()[0] + margin.get_legend_handles_labels()[0]
    ax.legend(handles, ["виручка", "прибуток", "маржа, %"], loc="upper left")
    ax.set_title("Виручка, прибуток і маржа за місяцями")
    _save_plot(fig, "monthly_chart")


def _plot_lsm(daily: pd.DataFrame, fits: dict[str, np.ndarray], models: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    titles = {"revenue": "Добова виручка", "profit": "Добовий прибуток"}
    for ax, key in zip(axes, ("revenue", "profit")):
        model = models[key]
        ax.plot(daily["date"], _thousands(daily[key]), color="#9e9e9e", linewidth=0.8, label="дані")
        ax.plot(daily["date"], _thousands(fits[key]), color="#e53935", linewidth=2,
                label=f"МНК-поліном степеня {model['degree']}, R² = {model['r2']:.3f}")
        ax.set_title(f"{titles[key]} і тренд МНК"); ax.set_ylabel("тис. грн"); ax.legend()
    axes[-1].set_xlabel("дата")
    _save_plot(fig, "lsm_chart")


def _plot_region_profit(dynamics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    for color, (region, part) in zip(REGION_COLORS, dynamics.groupby("region")):
        ax.plot(part["month"], _thousands(part["profit"]), color=color, marker="o", label=region)
        ax.plot(part["month"], _thousands(part["trend"]), color=color, linestyle="--", linewidth=1)
    ax.plot([], [], color="#616161", linestyle="--", label="лінійний тренд МНК")
    ax.set_xticks(range(1, 13), MONTH_NAMES)
    ax.set_title("Динаміка місячного прибутку за регіонами")
    ax.set_xlabel("місяць 2021 року"); ax.set_ylabel("прибуток, тис. грн")
    ax.legend(ncol=3, fontsize=9)
    _save_plot(fig, "region_chart")


def _plot_orders_groups(summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    titles = {"region": "за регіонами", "category": "за категоріями", "salesperson": "за менеджерами"}
    for ax, (column, title) in zip(axes, titles.items()):
        group = summary["groups"][column]
        ax.barh(list(group)[::-1], [v["revenue"] for v in group.values()][::-1], color="#3a7bd5")
        ax.set_title(f"Виручка {title}", fontsize=11); ax.set_xlabel("USD")
        ax.tick_params(axis="y", labelsize=9)
    _save_plot(fig, "orders_groups")


def _plot_orders_daily(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(daily["day"], daily["revenue"], color="#9e9e9e", label="виручка за день")
    ax.plot(daily["day"], daily["cumulative"], color="#3a7bd5", marker="o", label="накопичена виручка")
    ax.plot(daily["day"], daily["trend"], color="#e53935", linestyle="--", label="лінійний тренд МНК")
    ax.set_xticks(range(1, ORDERS_MONTH_DAYS + 1, 2))
    ax.set_title("Виручка замовлень Data_Set_8 за днями січня 2015 року")
    ax.set_xlabel("день місяця"); ax.set_ylabel("USD"); ax.legend()
    _save_plot(fig, "orders_chart")


def _plot_fee(orders: pd.DataFrame, fitted: np.ndarray, model: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = np.argsort(orders["revenue"].to_numpy())
    ax.scatter(orders["revenue"], orders["fee"], color="#3a7bd5", label="замовлення")
    ax.plot(orders["revenue"].to_numpy()[order], fitted[order], color="#e53935",
            label=f"МНК: Fee = {model['b0']:.2f} + {model['b1']:.4f} Revenue, R² = {model['r2']:.4f}")
    ax.set_title("Вартість доставки і виручка замовлення")
    ax.set_xlabel("виручка, USD"); ax.set_ylabel("вартість доставки, USD"); ax.legend()
    _save_plot(fig, "orders_fee")


def _print_summary(preliminary: dict, models: dict, trends: dict, orders_summary: dict,
                   verification: dict) -> None:
    totals = preliminary["totals"]
    print("\nSummary")
    print(f"  Sales: {preliminary['parsing']['rows']} rows, revenue={totals['revenue']:.0f} "
          f"profit={totals['profit']:.0f} margin={totals['margin_pct']:.2f}%")
    for key, model in models.items():
        print(f"  LSM daily {key}: degree={model['degree']} R2={model['r2']}")
    for region, item in trends.items():
        print(f"  {region}: slope={item['slope_per_month']} UAH/month ({item['slope_pct']}%) R2={item['r2']}")
    print(f"  Data_Set_8: {orders_summary['orders']} orders, revenue={orders_summary['revenue_total']} "
          f"fee b1={orders_summary['fee_model']['b1']} R2={orders_summary['fee_model']['r2']}")
    synthetic = verification["lsm"]["synthetic"]
    print(f"  Verification: polyfit diff={verification['lsm']['polyfit_max_abs_diff']}, "
          f"synthetic coeff error {synthetic['rel_error_pct']}%")
    print("Output files:")
    for path in OUTPUT_FILES.values():
        if isinstance(path, Path) and path.exists():
            print(f"  [OK] {path}")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    raw_sales, parsing = load_sales()
    sales = add_indicators(raw_sales)
    preliminary = describe_sales(sales, parsing)
    daily = aggregate_daily(sales)
    _save_json(preliminary, "preliminary")
    _plot_daily(daily, sales)

    monthly = aggregate_monthly(sales)
    kpi = compute_region_kpi(sales)
    _save_csv(monthly.round(3), "monthly")
    _plot_monthly(monthly)
    _save_csv(kpi.round(3), "region_kpi")

    models, fits = {}, {}
    for key in ("revenue", "profit"):
        models[key], fits[key] = select_degree(daily[key].to_numpy(), LSM_DEGREES)
    _save_json(models, "lsm_model")
    _plot_lsm(daily, fits, models)

    dynamics, pivot, trends = build_region_dynamics(sales)
    _save_csv(pivot.round(2), "region_profit")
    _plot_region_profit(dynamics)
    _save_json(trends, "region_trends")

    orders, sheet_title = load_orders()
    orders_summary = {"sheet_title": sheet_title, **summarize_orders(orders)}
    orders_daily, orders_summary["cumulative_trend"] = aggregate_orders_daily(orders, ORDERS_MONTH_DAYS)
    orders_summary["fee_model"], fee_fitted = fit_fee_model(orders)
    _save_json(orders_summary, "orders_summary")
    _plot_orders_groups(orders_summary)
    _save_csv(orders_daily.round(2), "orders_daily")
    _plot_orders_daily(orders_daily)
    _plot_fee(orders, fee_fitted, orders_summary["fee_model"])

    verification = {
        "data": check_consistency(sales, parsing, monthly, kpi, dynamics),
        "lsm":  verify_lsm(daily["profit"].to_numpy(), models["profit"]["degree"],
                           VERIFY_COEFFS, VERIFY_SIGMA, rng),
    }
    _save_json(verification, "verification")

    _print_summary(preliminary, models, trends, orders_summary, verification)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
