"""Load the UCI Bank Marketing (bank-additional-full) dataset.

Works with both the official UCI file (semicolon-separated, dotted column
names like `emp.var.rate`, target "yes"/"no") and comma-separated copies with
underscore names and a 0/1 target. Everything is normalised to:
underscore column names and an integer target `y` (1 = subscribed).
"""
import pandas as pd

from .config import DATA_RAW, TARGET


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    # Sniff the separator from the header line
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, sep=sep)

    df.columns = [c.strip().strip('"').replace(".", "_") for c in df.columns]
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = (df[TARGET].str.strip().str.lower() == "yes").astype(int)
    return df
