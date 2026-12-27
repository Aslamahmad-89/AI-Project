
import pandas as pd


def validate_dataframe(df):
    """Validate the input dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return True


def dataset_overview(df):
    """Return basic dataset information."""

    validate_dataframe(df)

    return {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        )
    }


def missing_values_report(df):
    """Generate a column-wise missing values report."""

    validate_dataframe(df)

    report = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    return report.sort_values(
        by="missing_percentage",
        ascending=False
    )


def duplicate_report(df):
    """Return duplicate row information."""

    validate_dataframe(df)

    duplicate_count = int(df.duplicated().sum())

    return {
        "duplicate_count": duplicate_count,
        "unique_rows": int(len(df) - duplicate_count)
    }


def numerical_summary(df):
    """Generate statistics for numerical columns."""

    validate_dataframe(df)

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        return pd.DataFrame()

    return numerical_df.describe().T.round(2)


def categorical_summary(df):
    """Generate summaries for categorical columns."""

    validate_dataframe(df)

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    if categorical_df.empty:
        return pd.DataFrame()

    summary = []

    for column in categorical_df.columns:
        summary.append({
            "column": column,
            "unique_values": int(df[column].nunique()),
            "most_frequent": str(
                df[column].mode().iloc[0]
            ) if not df[column].mode().empty else None,
            "most_frequent_count": int(
                df[column].value_counts().iloc[0]
            ) if not df[column].value_counts().empty else 0
        })

    return pd.DataFrame(summary)


def correlation_report(df):
    """Calculate correlations between numerical columns."""

    validate_dataframe(df)

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return pd.DataFrame()

    return numerical_df.corr().round(3)
