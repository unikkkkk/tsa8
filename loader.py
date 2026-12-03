from pathlib import Path

import pandas as pd

from config import (
    ORDERS_COLUMNS, ORDERS_FILE, ORDERS_HEADER_ROW, REGION_COLUMNS, SALES_COLUMNS, SALES_FILE,
    STOP_MARKER,
)


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing")


def load_sales() -> tuple[pd.DataFrame, dict]:
    _require(SALES_FILE)
    raw = pd.read_excel(SALES_FILE, sheet_name=0)
    regions = raw[list(REGION_COLUMNS)].dropna().rename(columns=REGION_COLUMNS)
    regions["store"] = regions["store"].astype(int)
    sales = raw[list(SALES_COLUMNS)].rename(columns=SALES_COLUMNS)
    stop_rows = int((sales["month_name"] == STOP_MARKER).sum())
    sales = sales[sales["month_name"] != STOP_MARKER]
    sales = sales.merge(regions, on="store", how="left")
    sales = sales.sort_values(["date", "store"], kind="stable").reset_index(drop=True)
    parsing = {
        "raw_rows":         len(raw),
        "stop_rows":        stop_rows,
        "rows":             len(sales),
        "unmapped_rows":    int(sales["region"].isna().sum()),
        "region_directory": len(regions),
    }
    print(f"[INFO] Loaded {len(sales)} sales rows from {SALES_FILE.name}, "
          f"{stop_rows} stop marker removed")
    return sales, parsing


def load_orders() -> tuple[pd.DataFrame, str]:
    _require(ORDERS_FILE)
    title = str(pd.read_excel(ORDERS_FILE, nrows=0).columns[0])
    raw = pd.read_excel(ORDERS_FILE, header=ORDERS_HEADER_ROW)
    orders = raw[list(ORDERS_COLUMNS)].rename(columns=ORDERS_COLUMNS).dropna(subset=["order_id"])
    print(f"[INFO] Loaded {len(orders)} orders from {ORDERS_FILE.name}")
    return orders.sort_values(["order_date", "order_id"]).reset_index(drop=True), title
