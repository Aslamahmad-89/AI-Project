
import pandas as pd


def generate_profile(df):
    """
    Generate a basic quality and statistical profile
    of the uploaded dataset.
    """

    profile = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": int(df.isnull().sum().sum()),

        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            2
        )
    }

    missing_report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isnull().sum().values,

        "missing_percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    data_types = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values
    })

    numeric_summary = df.describe().T

    return {
        "profile": profile,
        "missing_report": missing_report,
        "data_types": data_types,
        "numeric_summary": numeric_summary
    }
