"""Validation and cleaning helpers for transaction data."""

import pandas as pd


REQUIRED_COLUMNS = [
    "CustomerID",
    "InvoiceNo",
    "InvoiceDate",
    "ProductID",
    "ProductName",
    "Category",
    "Quantity",
    "UnitPrice",
]


def normalize_column_names(data):
    """Normalize whitespace and case while preserving canonical column spelling."""
    frame = data.copy()
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    rename = {}
    for required in REQUIRED_COLUMNS:
        original = lookup.get(required.lower())
        if original is not None and original != required:
            rename[original] = required
    return frame.rename(columns=rename)


def validate_required_columns(data):
    """Raise a useful error when the uploaded data lacks required fields."""
    frame = normalize_column_names(data)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {', '.join(missing)}.")
    return frame


def preprocess_transactions(data):
    """Clean transaction rows and report exactly what was removed or imputed."""
    frame = validate_required_columns(data)
    initial_rows = len(frame)
    missing_before = int(frame[REQUIRED_COLUMNS].isna().sum().sum())
    frame = frame.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(frame)

    missing_required = int(frame[REQUIRED_COLUMNS].isna().any(axis=1).sum())
    frame = frame.dropna(subset=REQUIRED_COLUMNS).copy()
    frame["CustomerID"] = frame["CustomerID"].astype(str).str.strip()
    frame["InvoiceNo"] = frame["InvoiceNo"].astype(str).str.strip()
    frame["ProductID"] = frame["ProductID"].astype(str).str.strip()
    frame["ProductName"] = frame["ProductName"].astype(str).str.strip()
    frame["Category"] = frame["Category"].astype(str).str.strip()

    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce", format="mixed")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    frame["UnitPrice"] = pd.to_numeric(frame["UnitPrice"], errors="coerce")
    invalid_numeric_or_date = int(
        (frame["InvoiceDate"].isna() | frame["Quantity"].isna() | frame["UnitPrice"].isna()).sum()
    )
    frame = frame.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"]).copy()
    non_positive = int(((frame["Quantity"] <= 0) | (frame["UnitPrice"] <= 0)).sum())
    frame = frame[(frame["Quantity"] > 0) & (frame["UnitPrice"] > 0)].copy()
    empty_identifiers = int(
        (
            frame["CustomerID"].eq("")
            | frame["InvoiceNo"].eq("")
            | frame["ProductID"].eq("")
        ).sum()
    )
    frame = frame[
        frame["CustomerID"].ne("") & frame["InvoiceNo"].ne("") & frame["ProductID"].ne("")
    ].copy()
    frame["TransactionAmount"] = frame["Quantity"] * frame["UnitPrice"]
    frame = frame.sort_values("InvoiceDate").reset_index(drop=True)

    report = {
        "input_rows": initial_rows,
        "clean_rows": len(frame),
        "duplicate_rows_removed": duplicates_removed,
        "rows_missing_required_fields_removed": missing_required,
        "invalid_date_or_numeric_rows_removed": invalid_numeric_or_date,
        "non_positive_quantity_or_price_rows_removed": non_positive,
        "rows_with_empty_identifiers_removed": empty_identifiers,
        "missing_required_cells_in_source": missing_before,
    }
    return frame, report
