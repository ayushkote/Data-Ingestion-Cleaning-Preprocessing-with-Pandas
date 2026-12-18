from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "raw_dataset.csv"
RAW_OUTPUT = ROOT / "data" / "messy_dataset.csv"
CLEAN_OUTPUT = ROOT / "output" / "clean_dataset.csv"


def generate_messy_dataset() -> pd.DataFrame:
    source = SOURCE.read_text(encoding="utf-8")
    source = source.replace(
        'out = Path("/mnt/data/task03_retail_sales_messy_12035_rows.csv")',
        f'out = Path(r"{RAW_OUTPUT}")',
    )
    namespace = {"__file__": str(ROOT / "clean_dataset.py")}
    exec(compile(source, str(SOURCE), "exec"), namespace)
    return namespace["df"]


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.drop_duplicates()

    text_columns = ["Customer_ID", "Product", "City", "Payment_Method", "Order_Status", "Category"]
    for column in text_columns:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()
            df[column] = df[column].replace("", pd.NA)

    df["Customer_ID"] = df["Customer_ID"].fillna("UNKNOWN")
    df["Product"] = df["Product"].fillna("Unknown")
    df["City"] = df["City"].fillna("Unknown").str.title()
    df["Payment_Method"] = df["Payment_Method"].fillna("Unknown").str.title()
    df["Order_Status"] = df["Order_Status"].fillna("Unknown").str.title()
    df["Category"] = df["Category"].fillna("Unknown").str.title()

    if "Quantity" in df.columns:
        quantity_median = df.loc[df["Quantity"].notna() & (df["Quantity"] > 0), "Quantity"].median()
        df["Quantity"] = df["Quantity"].where(df["Quantity"] > 0, quantity_median)
        df["Quantity"] = df["Quantity"].fillna(quantity_median).astype(int)

    if "Unit_Price" in df.columns:
        df["Unit_Price"] = df["Unit_Price"].where(df["Unit_Price"] > 0)
        product_medians = df.groupby("Product", dropna=True)["Unit_Price"].median()
        df["Unit_Price"] = df.apply(
            lambda row: product_medians.get(row["Product"], np.nan)
            if pd.isna(row["Unit_Price"])
            else row["Unit_Price"],
            axis=1,
        )
        df["Unit_Price"] = df["Unit_Price"].fillna(df["Unit_Price"].median()).round(2)

    if "Order_Date" in df.columns:
        df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
        df = df.dropna(subset=["Order_Date"])
        df["Order_Date"] = df["Order_Date"].dt.strftime("%Y-%m-%d")

    numeric_columns = ["Sales", "Cost", "Profit", "Discount_Percent"]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            df[column] = df[column].fillna(df[column].median())

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Dataset generator not found: {SOURCE}")

    messy = generate_messy_dataset()
    messy.to_csv(RAW_OUTPUT, index=False)

    clean = clean_dataset(messy)
    CLEAN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_OUTPUT, index=False)

    print(f"Messy rows: {len(messy):,}")
    print(f"Clean rows: {len(clean):,}")
    print(f"Clean output: {CLEAN_OUTPUT}")
    print(f"Missing values remaining: {int(clean.isna().sum().sum())}")


if __name__ == "__main__":
    main()
