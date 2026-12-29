
import pandas as pd
import numpy as np


def generate_business_insights(df):

    if df is None or df.empty:
        return ["Dataset is empty. Upload a valid dataset."]

    insights = []

    # -----------------------------------------
    # 1. DATASET OVERVIEW
    # -----------------------------------------

    rows, columns = df.shape

    insights.append(
        f"The dataset contains {rows:,} records and {columns} columns."
    )

    # -----------------------------------------
    # 2. MISSING VALUES
    # -----------------------------------------

    missing = df.isnull().sum()
    missing_columns = missing[missing > 0]

    if not missing_columns.empty:

        for column, count in missing_columns.items():

            percentage = (count / rows) * 100

            insights.append(
                f"'{column}' contains {count:,} missing values "
                f"({percentage:.2f}% of records)."
            )

    else:

        insights.append(
            "No missing values were detected in the dataset."
        )

    # -----------------------------------------
    # 3. DUPLICATE RECORDS
    # -----------------------------------------

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        insights.append(
            f"The dataset contains {duplicate_count:,} duplicate rows."
        )

    else:

        insights.append(
            "No duplicate rows were detected."
        )

    # -----------------------------------------
    # 4. NUMERICAL ANALYSIS
    # -----------------------------------------

    numeric_df = df.select_dtypes(include="number")

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        if len(series) < 5:
            continue

        mean_value = series.mean()
        median_value = series.median()
        std_value = series.std()

        if pd.isna(std_value):
            continue

        # Mean and median comparison
        if mean_value > median_value:

            insights.append(
                f"'{column}' has a mean greater than its median, "
                "suggesting a possible right-skewed distribution."
            )

        elif mean_value < median_value:

            insights.append(
                f"'{column}' has a mean lower than its median, "
                "suggesting a possible left-skewed distribution."
            )

        # IQR-based outlier detection
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr > 0:

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_count = int(
                (
                    (series < lower_bound)
                    | (series > upper_bound)
                ).sum()
            )

            outlier_percentage = (
                outlier_count / len(series)
            ) * 100

            if outlier_count > 0:

                insights.append(
                    f"'{column}' contains {outlier_count:,} "
                    f"potential outliers ({outlier_percentage:.2f}%). "
                    "These values require further investigation."
                )

    # -----------------------------------------
    # 5. CORRELATION ANALYSIS
    # -----------------------------------------

    if numeric_df.shape[1] >= 2:

        correlation_matrix = numeric_df.corr()

        for i in range(len(correlation_matrix.columns)):

            for j in range(i + 1, len(correlation_matrix.columns)):

                col1 = correlation_matrix.columns[i]
                col2 = correlation_matrix.columns[j]

                correlation = correlation_matrix.iloc[i, j]

                if pd.isna(correlation):
                    continue

                if abs(correlation) >= 0.7:

                    direction = (
                        "positive"
                        if correlation > 0
                        else "negative"
                    )

                    insights.append(
                        f"'{col1}' and '{col2}' show a strong "
                        f"{direction} correlation "
                        f"(r = {correlation:.2f}). "
                        "Correlation does not establish causation."
                    )

    # -----------------------------------------
    # 6. CATEGORY-WISE NUMERICAL COMPARISON
    # -----------------------------------------

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    for category_column in categorical_columns:

        if not 2 <= df[category_column].nunique() <= 10:
            continue

        for numeric_column in numeric_df.columns:

            comparison_data = df[
                [category_column, numeric_column]
            ].dropna()

            if len(comparison_data) < 5:
                continue

            grouped = (
                comparison_data
                .groupby(category_column)[numeric_column]
                .mean()
            )

            if len(grouped) < 2:
                continue

            highest_category = grouped.idxmax()
            lowest_category = grouped.idxmin()

            insights.append(
                f"For '{numeric_column}', the highest average "
                f"is in '{category_column}' category "
                f"'{highest_category}' ({grouped.max():.2f}), "
                f"while the lowest is in "
                f"'{lowest_category}' ({grouped.min():.2f})."
            )

    # -----------------------------------------
    # 7. FINAL RESULT
    # -----------------------------------------

    if len(insights) == 0:
        insights.append(
            "No significant patterns were detected automatically."
        )

    return insights
