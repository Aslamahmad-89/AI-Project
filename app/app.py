
import streamlit as st

from src.data.loader import load_dataset
from src.data.profiler import generate_profile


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

    except Exception as error:

        st.error(str(error))


if __name__ == "__main__":
    main()
