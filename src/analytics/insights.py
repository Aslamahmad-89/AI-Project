
import pandas as pd
import numpy as np


# =========================================================
# CONFIGURATION
# =========================================================

MAX_INSIGHTS = 15
MAX_CORRELATIONS = 5
MAX_OUTLIER_INSIGHTS = 3

# Columns that usually do not provide meaningful business insights.
IGNORED_COLUMNS = {
    "employeenumber",
    "employeeid",
    "id",
    "index",
    "employeecount",
    "standardhours"
}

# Recognized business outcome / target columns.
TARGET_NAMES = {
    "attrition",
    "churn",
    "default",
    "outcome",
    "status",
    "target",
    "leftcompany",
    "resigned"
}


def _normalize_name(column):
    return str(column).strip().lower().replace(" ", "").replace("_", "")


def _is_ignored_column(column):
    return _normalize_name(column) in IGNORED_COLUMNS


def _find_target_columns(df):

    targets = []

    for column in df.columns:

        normalized = _normalize_name(column)

        if normalized in TARGET_NAMES:
            targets.append(column)

    return targets


# =========================================================
# MAIN BUSINESS INSIGHTS
# =========================================================

def generate_business_insights(df):

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return ["Dataset is empty. Upload a valid dataset."]

    insights = []

    rows, columns = df.shape

    # -----------------------------------------------------
    # 1. DATASET OVERVIEW
    # -----------------------------------------------------

    insights.append(
        f"The dataset contains {rows:,} records and "
        f"{columns:,} columns."
    )

    # -----------------------------------------------------
    # 2. DATA QUALITY
    # -----------------------------------------------------

    missing_total = int(df.isnull().sum().sum())
    missing_percentage = (
        missing_total / (rows * columns)
    ) * 100

    if missing_total > 0:

        insights.append(
            f"The dataset contains {missing_total:,} missing values "
            f"({missing_percentage:.2f}% of all cells)."
        )

        missing_columns = (
            df.isnull().sum()
            .sort_values(ascending=False)
        )

        for column, count in missing_columns.items():

            if count == 0:
                continue

            percentage = (count / rows) * 100

            insights.append(
                f"'{column}' has {count:,} missing values "
                f"({percentage:.2f}% of records)."
            )

            if len(insights) >= 5:
                break

    else:

        insights.append(
            "No missing values were detected in the dataset."
        )

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count:

        insights.append(
            f"The dataset contains {duplicate_count:,} duplicate rows."
        )

    else:

        insights.append(
            "No duplicate rows were detected."
        )

    # -----------------------------------------------------
    # 3. SELECT USEFUL NUMERICAL COLUMNS
    # -----------------------------------------------------

    numeric_df = df.select_dtypes(
        include="number"
    ).copy()

    useful_numeric_columns = []

    for column in numeric_df.columns:

        if _is_ignored_column(column):
            continue

        series = numeric_df[column].dropna()

        if len(series) < 5:
            continue

        # Skip constant and almost constant columns.
        if series.nunique() <= 1:
            continue

        useful_numeric_columns.append(column)

    numeric_df = numeric_df[useful_numeric_columns]

    # -----------------------------------------------------
    # 4. NUMERICAL DISTRIBUTION
    # -----------------------------------------------------

    distribution_insights = []

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        mean_value = series.mean()
        median_value = series.median()

        if pd.isna(mean_value) or pd.isna(median_value):
            continue

        difference = abs(mean_value - median_value)

        # Avoid reporting insignificant mean/median differences.
        if abs(median_value) > 0:
            relative_difference = difference / abs(median_value)
        else:
            relative_difference = 0

        if relative_difference >= 0.25:

            if mean_value > median_value:
                direction = "right-skewed"

            else:
                direction = "left-skewed"

            distribution_insights.append(
                f"'{column}' may have a {direction} distribution "
                f"(mean: {mean_value:.2f}, "
                f"median: {median_value:.2f})."
            )

    insights.extend(distribution_insights[:3])

    # -----------------------------------------------------
    # 5. POTENTIAL OUTLIERS
    # -----------------------------------------------------

    outlier_results = []

    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr <= 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (series < lower_bound)
                | (series > upper_bound)
            ).sum()
        )

        if outlier_count == 0:
            continue

        percentage = (outlier_count / len(series)) * 100

        # Avoid highlighting negligible outlier percentages.
        if percentage < 0.5:
            continue

        outlier_results.append(
            (
                percentage,
                f"'{column}' contains {outlier_count:,} "
                f"potential outliers ({percentage:.2f}%). "
                "These observations may require investigation."
            )
        )

    outlier_results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    for _, insight in outlier_results[:MAX_OUTLIER_INSIGHTS]:
        insights.append(insight)

    # -----------------------------------------------------
    # 6. STRONG CORRELATIONS
    # -----------------------------------------------------

    if numeric_df.shape[1] >= 2:

        correlation_matrix = numeric_df.corr()

        correlation_results = []

        for i in range(len(correlation_matrix.columns)):

            for j in range(i + 1, len(correlation_matrix.columns)):

                col1 = correlation_matrix.columns[i]
                col2 = correlation_matrix.columns[j]

                correlation = correlation_matrix.iloc[i, j]

                if pd.isna(correlation):
                    continue

                if abs(correlation) >= 0.70:

                    direction = (
                        "positive"
                        if correlation > 0
                        else "negative"
                    )

                    correlation_results.append(
                        (
                            abs(correlation),
                            f"'{col1}' and '{col2}' show a strong "
                            f"{direction} correlation "
                            f"(r = {correlation:.2f}). "
                            "Correlation does not establish causation."
                        )
                    )

        correlation_results.sort(
            key=lambda item: item[0],
            reverse=True
        )

        for _, insight in correlation_results[:MAX_CORRELATIONS]:
            insights.append(insight)

    # -----------------------------------------------------
    # 7. BUSINESS OUTCOME ANALYSIS
    # -----------------------------------------------------

    target_columns = _find_target_columns(df)

    for target_column in target_columns:

        target_data = df[target_column].dropna()

        if not 2 <= target_data.nunique() <= 10:
            continue

        # Show target distribution.
        distribution = (
            target_data.value_counts(normalize=True) * 100
        )

        for category, percentage in distribution.head(3).items():

            insights.append(
                f"'{category}' represents {percentage:.2f}% "
                f"of the non-missing '{target_column}' records."
            )

        # Compare numeric columns only against the identified outcome.
        for numeric_column in numeric_df.columns:

            comparison_data = df[
                [target_column, numeric_column]
            ].dropna()

            if len(comparison_data) < 10:
                continue

            grouped = (
                comparison_data
                .groupby(target_column)[numeric_column]
                .agg(["mean", "count"])
            )

            # Require at least 5 records in every category.
            grouped = grouped[grouped["count"] >= 5]

            if len(grouped) < 2:
                continue

            highest_category = grouped["mean"].idxmax()
            lowest_category = grouped["mean"].idxmin()

            highest_mean = grouped.loc[highest_category, "mean"]
            lowest_mean = grouped.loc[lowest_category, "mean"]

            if highest_mean == 0:
                continue

            difference = abs(highest_mean - lowest_mean)
            relative_difference = (
                difference / abs(highest_mean)
            )

            # Skip small differences.
            if relative_difference < 0.15:
                continue

            insights.append(
                f"For '{numeric_column}', the average is "
                f"{highest_mean:.2f} in '{target_column}' category "
                f"'{highest_category}' and {lowest_mean:.2f} in "
                f"category '{lowest_category}'. "
                "This is an observed group difference, not proof "
                "of causation."
            )

            if len(insights) >= MAX_INSIGHTS:
                break

        if len(insights) >= MAX_INSIGHTS:
            break

    # -----------------------------------------------------
    # 8. FINAL OUTPUT
    # -----------------------------------------------------

    if len(insights) <= 2:

        insights.append(
            "Limited additional business patterns were identified "
            "using the current automated analysis rules."
        )

    return insights[:MAX_INSIGHTS]
