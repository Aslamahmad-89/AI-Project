
import pandas as pd


def get_dataset_overview(df):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    }


def get_column_summary(df, column):

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    series = df[column]

    return {
        "column": column,
        "data_type": str(series.dtype),
        "unique_values": int(series.nunique()),
        "missing_values": int(series.isnull().sum()),
        "sample_values": series.dropna().head(5).tolist()
    }


def get_numeric_statistics(df, column):

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' is not numeric.")

    series = df[column]

    return {
        "column": column,
        "mean": float(series.mean()) if series.notna().any() else None,
        "median": float(series.median()) if series.notna().any() else None,
        "minimum": float(series.min()) if series.notna().any() else None,
        "maximum": float(series.max()) if series.notna().any() else None,
        "sum": float(series.sum()) if series.notna().any() else None
    }


def get_category_counts(df, column):

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    if df[column].nunique() > 100:
        raise ValueError("Too many unique categories for this operation.")

    return df[column].value_counts(dropna=False).to_dict()


def get_grouped_average(df, group_column, value_column):

    if group_column not in df.columns:
        raise ValueError(f"Column '{group_column}' not found.")

    if value_column not in df.columns:
        raise ValueError(f"Column '{value_column}' not found.")

    if not pd.api.types.is_numeric_dtype(df[value_column]):
        raise ValueError(f"Column '{value_column}' must be numeric.")

    result = (
        df.groupby(group_column, dropna=False)[value_column]
        .mean()
        .round(2)
        .reset_index()
    )

    return result.to_dict(orient="records")


def get_grouped_count(df, group_column):

    if group_column not in df.columns:
        raise ValueError(
            f"Column '{group_column}' not found."
        )

    result = (
        df.groupby(group_column, dropna=False)
        .size()
        .reset_index(name="employee_count")
        .sort_values(
            by="employee_count",
            ascending=False
        )
    )

    return result.to_dict(orient="records")

