
import pandas as pd


def identify_column_role(column_name, series):
    """
    Identify a possible business role of a column.
    This is a heuristic, not a guaranteed interpretation.
    """

    name = column_name.lower()

    identifier_keywords = [
        "id", "employee_number", "customer_number",
        "record_number", "code"
    ]

    date_keywords = [
        "date", "time", "year", "month"
    ]

    if any(keyword in name for keyword in identifier_keywords):
        return "Possible Identifier"

    if any(keyword in name for keyword in date_keywords):
        return "Possible Date/Time"

    if pd.api.types.is_numeric_dtype(series):
        return "Numerical Feature"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "Date/Time Feature"

    if series.nunique(dropna=True) <= 20:
        return "Categorical Feature"

    return "Text/Categorical Feature"


def build_dataset_context(df):
    """
    Generate structured context about the uploaded dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    context = {
        "dataset_overview": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        },
        "column_information": []
    }

    for column in df.columns:

        series = df[column]

        column_info = {
            "column_name": str(column),
            "data_type": str(series.dtype),
            "unique_values": int(series.nunique(dropna=True)),
            "missing_values": int(series.isnull().sum()),
            "possible_role": identify_column_role(
                str(column), series
            )
        }

        if pd.api.types.is_numeric_dtype(series):
            column_info["statistics"] = {
                "mean": round(float(series.mean()), 2)
                if series.notna().any() else None,

                "minimum": float(series.min())
                if series.notna().any() else None,

                "maximum": float(series.max())
                if series.notna().any() else None
            }

        context["column_information"].append(column_info)

    return context


def context_to_text(context):
    """
    Convert structured dataset context into readable text.
    """

    overview = context["dataset_overview"]

    lines = [
        "DATASET OVERVIEW",
        f"Rows: {overview['rows']}",
        f"Columns: {overview['columns']}",
        f"Missing Values: {overview['missing_values']}",
        f"Duplicate Rows: {overview['duplicate_rows']}",
        "",
        "COLUMN INFORMATION"
    ]

    for column in context["column_information"]:

        lines.append(
            f"""
Column: {column['column_name']}
Data Type: {column['data_type']}
Unique Values: {column['unique_values']}
Missing Values: {column['missing_values']}
Possible Role: {column['possible_role']}
"""
        )

        if "statistics" in column:
            lines.append(
                f"Statistics: {column['statistics']}"
            )

    return "\n".join(lines)
