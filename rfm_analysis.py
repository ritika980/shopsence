"""Customer-level RFM metric calculation."""

import pandas as pd


def calculate_rfm(transactions):
    """Calculate recency in days, distinct invoice count, and net purchase value."""
    if transactions.empty:
        raise ValueError("There are no valid transaction rows to analyze.")
    required = {"CustomerID", "InvoiceNo", "InvoiceDate", "TransactionAmount"}
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Cannot calculate RFM; cleaned transactions lack: {', '.join(sorted(missing))}.")

    reference_date = transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    grouped = transactions.groupby("CustomerID", sort=False).agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TransactionAmount", "sum"),
    )
    grouped["Recency"] = (reference_date - grouped["LastPurchaseDate"].dt.normalize()).dt.days
    result = grouped.reset_index()
    result["Frequency"] = result["Frequency"].astype(int)
    result["Monetary"] = result["Monetary"].round(2)
    return result[["CustomerID", "Recency", "Frequency", "Monetary", "LastPurchaseDate"]]
