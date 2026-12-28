import streamlit as st

from src.data.loader import load_dataset
from src.data.profiler import generate_profile
from src.analytics.eda import (
    dataset_overview,
    missing_values_report,
    duplicate_report,
    numerical_summary,
    categorical_summary,
    correlation_report
)
from src.ai.context_builder import (
    build_dataset_context,
    context_to_text
)
from src.ai.chat_ui import render_ai_chat


def main():

    st.set_page_config(
        page_title="AI Business Intelligence Copilot",
        page_icon="📊",
        layout="wide"
    )

    st.title("AI Business Intelligence Copilot")

    st.markdown(
        "### Your intelligent business data analysis workspace"
    )

    st.write(
        "Upload your business dataset to explore "
        "its structure, quality and statistics."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is None:
        st.info("Upload a dataset to get started.")
        return

    try:

        df = load_dataset(uploaded_file)

        results = generate_profile(df)

        profile = results["profile"]

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Rows",
            profile["total_rows"]
        )

        col2.metric(
            "Total Columns",
            profile["total_columns"]
        )

        col3.metric(
            "Missing Values",
            profile["missing_values"]
        )

        col4.metric(
            "Duplicate Rows",
            profile["duplicate_rows"]
        )

        st.divider()

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # -----------------------------------------
        # AUTOMATED DATA ANALYSIS
        # -----------------------------------------

        st.divider()

        st.header("Automated Data Analysis")

        # 1. Dataset Overview
        overview = dataset_overview(df)

        st.subheader("Dataset Quality Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", overview["total_rows"])
        col2.metric("Total Columns", overview["total_columns"])
        col3.metric("Missing Values", overview["missing_values"])
        col4.metric("Duplicate Rows", overview["duplicate_rows"])

        st.caption(
            f"Memory Usage: {overview['memory_usage_mb']} MB"
        )

        # 2. Missing Values
        st.subheader("Missing Values Analysis")

        missing_report = missing_values_report(df)

        missing_report = missing_report[
            missing_report["missing_count"] > 0
        ]

        if missing_report.empty:
            st.success("No missing values found!")
        else:
            st.dataframe(missing_report, use_container_width=True)

        # 3. Duplicate Analysis
        st.subheader("Duplicate Records")

        duplicates = duplicate_report(df)

        st.write(
            f"Duplicate Rows: {duplicates['duplicate_count']}"
        )

        st.write(
            f"Unique Rows: {duplicates['unique_rows']}"
        )

        # 4. Numerical Analysis
        st.subheader("Numerical Statistics")

        num_summary = numerical_summary(df)

        if num_summary.empty:
            st.info("No numerical columns found.")
        else:
            st.dataframe(num_summary, use_container_width=True)

        # 5. Categorical Analysis
        st.subheader("Categorical Analysis")

        cat_summary = categorical_summary(df)

        if cat_summary.empty:
            st.info("No categorical columns found.")
        else:
            st.dataframe(cat_summary, use_container_width=True)

        # 6. Correlation Analysis
        st.subheader("Feature Correlation")

        corr = correlation_report(df)

        if corr.empty:
            st.info("Not enough numerical columns for correlation.")
        else:
            st.dataframe(corr, use_container_width=True)

        # -----------------------------------------
        # AI DATASET UNDERSTANDING
        # -----------------------------------------

        st.divider()

        st.header("AI Dataset Understanding")

        with st.expander("View Generated Dataset Context"):

            dataset_context = build_dataset_context(df)

            st.text(
                context_to_text(dataset_context)
            )

        # -----------------------------------------
        # EXISTING PROFILER SECTIONS
        # -----------------------------------------

        st.divider()

        st.subheader("Column Information")

        st.dataframe(
            results["data_types"],
            use_container_width=True
        )

        st.subheader("Missing Values Report")

        st.dataframe(
            results["missing_report"],
            use_container_width=True
        )

        st.subheader("Numerical Statistics")

        if not results["numeric_summary"].empty:

            st.dataframe(
                results["numeric_summary"],
                use_container_width=True
            )

        else:

            st.info("No numerical columns found.")

        st.caption(
            f"Memory usage: {profile['memory_usage_mb']} MB"
        )
        render_ai_chat(df)

    except Exception as error:

        st.error(str(error))

        


if __name__ == "__main__":
    main()
