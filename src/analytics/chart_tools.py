import pandas as pd
import plotly.express as px


def validate_dataframe(df):
    """Validate the uploaded dataset."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty. Please upload a valid dataset.")


def create_category_bar_chart(df, category_column):
    """Create a bar chart showing category-wise record counts."""

    validate_dataframe(df)

    if category_column not in df.columns:
        raise ValueError(f"Column '{category_column}' does not exist.")

    if df[category_column].nunique() > 30:
        raise ValueError("Too many categories. Choose a column with 30 or fewer unique values.")

    chart_data = (
        df[category_column]
        .fillna("Missing")
        .value_counts()
        .reset_index()
    )

    chart_data.columns = [category_column, "Count"]

    fig = px.bar(
        chart_data,
        x=category_column,
        y="Count",
        title=f"Count by {category_column}",
        text="Count"
    )

    fig.update_layout(
        xaxis_title=category_column,
        yaxis_title="Number of Records",
        template="plotly_white"
    )

    return fig


def create_grouped_average_chart(df, group_column, value_column):
    """Compare the average numeric value across categories."""

    validate_dataframe(df)

    if group_column not in df.columns or value_column not in df.columns:
        raise ValueError("Please select valid dataset columns.")

    if not pd.api.types.is_numeric_dtype(df[value_column]):
        raise ValueError(f"'{value_column}' must be a numeric column.")

    if df[group_column].nunique() > 30:
        raise ValueError("Too many groups. Choose a column with 30 or fewer unique values.")

    chart_data = (
        df.groupby(group_column, dropna=False)[value_column]
        .mean()
        .reset_index()
    )

    chart_data[group_column] = chart_data[group_column].fillna("Missing")

    fig = px.bar(
        chart_data,
        x=group_column,
        y=value_column,
        title=f"Average {value_column} by {group_column}",
        text_auto=".2f"
    )

    fig.update_layout(
        xaxis_title=group_column,
        yaxis_title=f"Average {value_column}",
        template="plotly_white"
    )

    return fig


def create_histogram(df, numeric_column):
    """Show the distribution of a numeric column."""

    validate_dataframe(df)

    if numeric_column not in df.columns:
        raise ValueError(f"Column '{numeric_column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(df[numeric_column]):
        raise ValueError(f"'{numeric_column}' must be numeric.")

    fig = px.histogram(
        df,
        x=numeric_column,
        title=f"Distribution of {numeric_column}",
        nbins=30
    )

    fig.update_layout(
        xaxis_title=numeric_column,
        yaxis_title="Frequency",
        template="plotly_white"
    )

    return fig


def create_correlation_heatmap(df):
    """Show correlations between numeric columns."""

    validate_dataframe(df)

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        raise ValueError("At least two numeric columns are required.")

    correlation = numeric_df.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Numerical Feature Correlation Heatmap",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    fig.update_layout(template="plotly_white")

    return fig