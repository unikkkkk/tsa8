from pathlib import Path

LAB_DIR    = Path(__file__).parent
DATA_DIR   = LAB_DIR / "data"
OUTPUT_DIR = LAB_DIR / "output"

SALES_FILE  = DATA_DIR / "sales_pr1.xls"
ORDERS_FILE = DATA_DIR / "data_set_8.xlsx"

SALES_COLUMNS = {
    "Код магазину":         "store",
    "Дата":                 "date",
    "Місяц":                "month_name",
    "КільКість реалізацій": "qty",
    "Собівартість одиниці": "unit_cost",
    "Ціна реализації":      "unit_price",
}
REGION_COLUMNS = {"Код магазину.1": "store", "Регіон": "region"}
STOP_MARKER    = "Стоп"

ORDERS_HEADER_ROW = 2
ORDERS_COLUMNS    = {
    "Order ID":     "order_id",
    "Order Date":   "order_date",
    "Shipped Date": "shipped_date",
    "Region":       "region",
    "Salesperson":  "salesperson",
    "Shipper Name": "shipper",
    "Payment Type": "payment",
    "Product Name": "product",
    "Category":     "category",
    "Unit Price":   "unit_price",
    "Quantity":     "qty",
    "Revenue":      "revenue",
    "Shipping Fee": "fee",
}

SEED = 42

LSM_DEGREES   = tuple(range(1, 9))
VERIFY_COEFFS = (1000.0, 600.0, -400.0, 300.0)
VERIFY_SIGMA  = 100.0

HIST_BINS         = 60
PROFIT_HIST_RANGE = (-60, 120)
ORDERS_MONTH_DAYS = 31

MONTH_NAMES = ["січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов", "лис", "гру"]

OUTPUT_FILES = {
    "preliminary":    OUTPUT_DIR / "01_preliminary.json",
    "daily_chart":    OUTPUT_DIR / "02_daily_series.png",
    "monthly":        OUTPUT_DIR / "03_monthly_indicators.csv",
    "monthly_chart":  OUTPUT_DIR / "04_monthly_indicators.png",
    "region_kpi":     OUTPUT_DIR / "05_region_kpi.csv",
    "lsm_model":      OUTPUT_DIR / "06_lsm_model.json",
    "lsm_chart":      OUTPUT_DIR / "07_lsm_trend.png",
    "region_profit":  OUTPUT_DIR / "08_region_profit.csv",
    "region_chart":   OUTPUT_DIR / "09_region_profit.png",
    "region_trends":  OUTPUT_DIR / "10_region_trends.json",
    "orders_summary": OUTPUT_DIR / "11_orders_summary.json",
    "orders_groups":  OUTPUT_DIR / "12_orders_groups.png",
    "orders_daily":   OUTPUT_DIR / "13_orders_daily.csv",
    "orders_chart":   OUTPUT_DIR / "14_orders_daily.png",
    "orders_fee":     OUTPUT_DIR / "15_orders_fee.png",
    "verification":   OUTPUT_DIR / "16_verification.json",
}
