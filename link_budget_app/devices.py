import pandas as pd


def read_curve_table(source, suffix: str, **kwargs):
    if suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(source, **kwargs)
    return pd.read_csv(source, **kwargs)
