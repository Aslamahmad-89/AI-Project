import streamlit as st
import sys
import uuid
import math
from pathlib import Path

import pandas as pd


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================
# PROJECT IMPORTS
# =========================================================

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

from src.analytics.kpi_dashboard import (
    calculate_hr_kpis,
    department_attrition_chart,
    gender_distribution_chart,
    job_role_income_chart,
    age_distribution_chart
)

from src.analytics.insights import generate_business_insights
from src.analytics.report_generator import generate_pdf_report

from src.ai.context_builder import (
    build_dataset_context,
    context_to_text
)

from src.ai.chat_ui import render_ai_chat
from src.ai.insight_explainer import explain_business_insights
from src.ai.hybrid_engine import ask_hybrid_question

from src.ai.evaluation import (
    evaluate_rag_response,
    evaluate_retrieval,
    run_rag_evaluation_suite
)

from src.rag.document_manager import process_uploaded_document
from src.rag.rag_engine import ask_document_question

from src.rag.vector_store import (
    list_document_sources,
    delete_document,
    search_documents
)


# =========================================================
# DATASET FILTERS
# =========================================================

def apply_dataset_filters(df):

    filtered_df = df.copy()

    st.sidebar.header("Dataset Filters")
    st.sidebar.caption("Filter your data interactively.")

    if st.sidebar.button("Reset All Filters"):

        keys_to_delete = [
            key for key in st.session_state.keys()
            if key.startswith("filter_cat_")
            or key.startswith("filter_num_")
        ]

        for key in keys_to_delete:
            del st.session_state[key]

        st.rerun()

    # -----------------------------
    # CATEGORICAL FILTERS
    # -----------------------------

    st.sidebar.subheader("Categorical Filters")

    categorical_columns = [
        col for col in df.columns
        if (
            not pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_datetime64_any_dtype(df[col])
            and 2 <= df[col].nunique() <= 50
        )
    ]

    for col in categorical_columns:

        options = df[col].dropna().unique().tolist()

        selected_values = st.sidebar.multiselect(
            f"Select {col}",
            options=options,
            default=options,
            format_func=str,
            key=f"filter_cat_{col}"
        )

        if len(selected_values) < len(options):

            filtered_df = filtered_df[
                filtered_df[col].isin(selected_values)
            ]

    if not categorical_columns:
        st.sidebar.info("No suitable categorical columns found.")

    # -----------------------------
    # NUMERICAL FILTERS
    # -----------------------------

    st.sidebar.divider()
    st.sidebar.subheader("Numerical Filters")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    for col in numeric_columns:

        values = df[col].dropna()

        if values.empty:
            continue

        minimum = float(values.min())
        maximum = float(values.max())

        if not math.isfinite(minimum) or not math.isfinite(maximum):
            continue

        if minimum == maximum:
            continue

        if pd.api.types.is_integer_dtype(df[col]):
            minimum = int(minimum)
            maximum = int(maximum)
            step = 1
        else:
            step = (maximum - minimum) / 100

        selected_range = st.sidebar.slider(
            f"{col} Range",
            min_value=minimum,
            max_value=maximum,
            value=(minimum, maximum),
            step=step,
            key=f"filter_num_{col}"
        )

        if selected_range != (minimum, maximum):

            filtered_df = filtered_df[
                filtered_df[col].between(
                    selected_range[0],
                    selected_range[1],
                    inclusive="both"
                )
            ]

    return filtered_df


# =========================================================
# KPI DASHBOARD
# =========================================================

def render_kpi_dashboard(df):

    st.header("Business KPI Dashboard")

    kpis = calculate_hr_kpis(df)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Employees",
        kpis.get("total_employees", "N/A")
    )

    col2.metric(
        "Attrition Count",
        kpis.get("attrition_count", "N/A")
    )

    col3.metric(
        "Attrition Rate",
        f"{kpis['attrition_rate']}%"
        if "attrition_rate" in kpis else "N/A"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Average Monthly Income",
        f"{kpis['average_monthly_income']:,.2f}"
        if "average_monthly_income" in kpis else "N/A"
    )

    col5.metric(
        "Average Employee Age",
        kpis.get("average_age", "N/A")
    )

    col6.metric(
        "Average Job Satisfaction",
        kpis.get("average_job_satisfaction", "N/A")
    )

    st.divider()
    st.subheader("Business Analytics")

    col1, col2 = st.columns(2)

    with col1:
        fig = department_attrition_chart(df)

        if fig is not None:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:
        fig = gender_distribution_chart(df)

        if fig is not None:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

    col3, col4 = st.columns(2)

    with col3:
        fig = job_role_income_chart(df)

        if fig is not None:
            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col4:
        fig = age_distribution_chart(df)

        if fig is not None:
            st.plotly_chart(
                fig,
                use_container_width=True
            )




# =========================================================
# SECURITY STATUS DISPLAY
# =========================================================

def render_security_status(result, section_name="Security Check"):
    """
    Display security metadata returned by RAG and Hybrid engines.
    """

    security = result.get("security")

    if not isinstance(security, dict):
        st.info(
            f"{section_name}: Security metadata was not returned "
            "by the AI engine."
        )
        return

    status = str(security.get("status", "UNKNOWN")).upper()
    risk_level = str(security.get("risk_level", "UNKNOWN")).upper()

    if status == "SAFE":
        st.success(f"{section_name}: SAFE")
    elif status == "WARNING":
        st.warning(
            f"{section_name}: WARNING — suspicious document content detected."
        )
    elif status == "BLOCKED":
        st.error(
            f"{section_name}: BLOCKED — the request was stopped by security checks."
        )
    elif status == "ERROR":
        st.error(
            f"{section_name}: Security or processing error."
        )
    else:
        st.info(f"{section_name}: {status}")

    details = []

    if "risk_level" in security:
        details.append(f"Risk level: {risk_level}")

    if "scanned_chunks" in security:
        details.append(
            f"Scanned chunks: {security['scanned_chunks']}"
        )

    if "suspicious_chunks" in security:
        details.append(
            f"Suspicious chunks: {security['suspicious_chunks']}"
        )

    if security.get("reason"):
        details.append(f"Details: {security['reason']}")

    if details:
        st.caption(" | ".join(details))


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    # -----------------------------------------
    # PAGE CONFIGURATION
    # -----------------------------------------

    st.set_page_config(
        page_title="AI Business Intelligence Copilot",
        page_icon="📊",
        layout="wide"
    )

    # -----------------------------------------
    # SESSION WORKSPACE
    # -----------------------------------------

    if "workspace_id" not in st.session_state:
        st.session_state.workspace_id = str(uuid.uuid4())

    workspace_id = st.session_state.workspace_id

    # -----------------------------------------
    # APPLICATION HEADER
    # -----------------------------------------

    st.title("AI Business Intelligence Copilot")

    st.markdown(
        "### Your intelligent business data analysis workspace"
    )

    st.write(
        "Upload your business dataset to explore its structure, "
        "quality, statistics and AI-powered insights."
    )

    st.divider()

    # =====================================================
    # DATASET UPLOAD
    # =====================================================

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is None:

        st.info("Upload a dataset to get started.")
        return

    try:

        df = load_dataset(uploaded_file)

        if df is None or df.empty:

            st.error("The uploaded dataset is empty.")
            return

        # =================================================
        # ORIGINAL DATASET OVERVIEW
        # =================================================

        original_profile = generate_profile(df)["profile"]

        st.success("Dataset uploaded successfully!")

        st.header("Original Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Rows",
            original_profile["total_rows"]
        )

        col2.metric(
            "Total Columns",
            original_profile["total_columns"]
        )

        col3.metric(
            "Missing Values",
            original_profile["missing_values"]
        )

        col4.metric(
            "Duplicate Rows",
            original_profile["duplicate_rows"]
        )

        st.divider()

        # =================================================
        # INTERACTIVE DATASET FILTERS
        # =================================================

        filtered_df = apply_dataset_filters(df)

        st.header("Filtered Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Rows", len(df))
        col2.metric("Filtered Rows", len(filtered_df))
        col3.metric("Rows Removed", len(df) - len(filtered_df))

        if filtered_df.empty:

            st.warning(
                "No records match the selected filters. "
                "Reset or change your filters."
            )

            return

        # =================================================
        # FILTERED DATASET PREVIEW
        # =================================================

        st.divider()
        st.subheader("Filtered Dataset Preview")

        st.dataframe(
            filtered_df.head(10),
            use_container_width=True
        )

        # =================================================
        # KPI DASHBOARD
        # =================================================

        st.divider()

        render_kpi_dashboard(filtered_df)

        # =================================================
        # AUTOMATED BUSINESS INSIGHTS
        # =================================================

        st.divider()
        st.header("Automated Business Insights")

        with st.spinner("Generating business insights..."):

            business_insights = generate_business_insights(
                filtered_df
            )

        if business_insights:

            for index, insight in enumerate(
                business_insights,
                start=1
            ):

                st.markdown(f"**{index}.** {insight}")

        else:

            st.info(
                "No business insights available for this dataset."
            )

       
        # =================================================
        # AI BUSINESS REPORT + PDF DOWNLOAD
        # =================================================

        st.divider()
        st.header("AI Business Report")

        st.write(
            "Generate an AI-powered explanation of your "
            "dataset findings and download the complete report as PDF."
        )

        if st.button(
            "Generate AI Report + PDF",
            key="generate_complete_business_report"
        ):

            with st.spinner("Generating AI business report..."):

                ai_report = explain_business_insights(
                    business_insights
                )

            if not ai_report or ai_report.startswith(
                "AI explanation failed:"
            ):

                st.error(
                    "AI report generation failed. "
                    "Please check Ollama and try again."
                )

            else:

                st.session_state["generated_ai_report"] = ai_report

                st.success("AI business report generated!")

                st.subheader("AI-Generated Business Explanation")
                st.markdown(ai_report)

                try:

                    pdf_report = generate_pdf_report(
                        filtered_df,
                        business_insights,
                        ai_report
                    )

                    st.download_button(
                        label="Download Business PDF Report",
                        data=pdf_report,
                        file_name="AI_Business_Intelligence_Report.pdf",
                        mime="application/pdf",
                        key="download_business_pdf"
                    )

                except Exception as error:

                    st.error(
                        f"PDF generation failed: {error}"
                    )


        # =================================================
        # AUTOMATED DATA ANALYSIS
        # =================================================

        st.divider()
        st.header("Automated Data Analysis")

        overview = dataset_overview(filtered_df)

        st.subheader("Dataset Quality Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", overview["total_rows"])
        col2.metric("Total Columns", overview["total_columns"])
        col3.metric("Missing Values", overview["missing_values"])
        col4.metric("Duplicate Rows", overview["duplicate_rows"])

        st.caption(
            f"Memory Usage: {overview['memory_usage_mb']} MB"
        )

        # -----------------------------
        # MISSING VALUES
        # -----------------------------

        st.subheader("Missing Values Analysis")

        missing_report = missing_values_report(filtered_df)

        missing_report = missing_report[
            missing_report["missing_count"] > 0
        ]

        if missing_report.empty:

            st.success("No missing values found!")

        else:

            st.dataframe(
                missing_report,
                use_container_width=True
            )

        # -----------------------------
        # DUPLICATE RECORDS
        # -----------------------------

        st.subheader("Duplicate Records")

        duplicates = duplicate_report(filtered_df)

        st.write(
            f"Duplicate Rows: {duplicates['duplicate_count']}"
        )

        st.write(
            f"Unique Rows: {duplicates['unique_rows']}"
        )

        # -----------------------------
        # NUMERICAL STATISTICS
        # -----------------------------

        st.subheader("Numerical Statistics")

        num_summary = numerical_summary(filtered_df)

        if num_summary.empty:

            st.info("No numerical columns found.")

        else:

            st.dataframe(
                num_summary,
                use_container_width=True
            )

        # -----------------------------
        # CATEGORICAL ANALYSIS
        # -----------------------------

        st.subheader("Categorical Analysis")

        cat_summary = categorical_summary(filtered_df)

        if cat_summary.empty:

            st.info("No categorical columns found.")

        else:

            st.dataframe(
                cat_summary,
                use_container_width=True
            )

        # -----------------------------
        # CORRELATION
        # -----------------------------

        st.subheader("Feature Correlation")

        corr = correlation_report(filtered_df)

        if corr.empty:

            st.info(
                "Not enough numerical columns for correlation."
            )

        else:

            st.dataframe(
                corr,
                use_container_width=True
            )

        # =================================================
        # AI DATASET UNDERSTANDING
        # =================================================

        st.divider()
        st.header("AI Dataset Understanding")

        with st.expander("View Generated Dataset Context"):

            dataset_context = build_dataset_context(
                filtered_df
            )

            st.text(
                context_to_text(dataset_context)
            )

        # =================================================
        # DETAILED COLUMN INFORMATION
        # =================================================

        st.divider()
        st.header("Detailed Column Information")

        filtered_results = generate_profile(filtered_df)

        st.subheader("Column Data Types")

        st.dataframe(
            filtered_results["data_types"],
            use_container_width=True
        )

        st.subheader("Missing Values Report")

        st.dataframe(
            filtered_results["missing_report"],
            use_container_width=True
        )

        st.subheader("Numerical Statistics")

        if not filtered_results["numeric_summary"].empty:

            st.dataframe(
                filtered_results["numeric_summary"],
                use_container_width=True
            )

        else:

            st.info("No numerical columns found.")

        st.caption(
            "Filtered Dataset Memory Usage: "
            f"{filtered_results['profile']['memory_usage_mb']} MB"
        )

        # =================================================
        # AI DATA ANALYST COPILOT
        # =================================================

        st.divider()
        st.header("AI Data Analyst Copilot")

        st.write(
            "Ask questions about your filtered dataset "
            "and get AI-powered analytical explanations."
        )

        render_ai_chat(filtered_df)

        # =================================================
        # BUSINESS DOCUMENT INTELLIGENCE
        # =================================================

        st.divider()
        st.header("Business Document Intelligence")

        st.write(
            "Upload business documents and ask questions "
            "using AI-powered document retrieval."
        )

        uploaded_docs = st.file_uploader(
            "Upload PDF or TXT documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="rag_document_uploader"
        )

        if st.button(
            "Process Documents",
            key="process_rag_documents"
        ):

            if not uploaded_docs:

                st.warning("Please upload at least one document.")

            else:

                for uploaded_document in uploaded_docs:

                    try:

                        with st.spinner(
                            f"Processing {uploaded_document.name}..."
                        ):

                            result = process_uploaded_document(
                                uploaded_document,
                                workspace_id=workspace_id
                            )

                        st.success(
                            f"{result['filename']}: "
                            f"{result['chunks']} chunks stored."
                        )

                    except ValueError as error:

                        st.error(
                            f"{uploaded_document.name}: {error}"
                        )

                    except Exception as error:

                        st.error(
                            f"Could not process "
                            f"{uploaded_document.name}: {error}"
                        )

        # =================================================
        # DOCUMENT QUESTION ANSWERING
        # =================================================

        st.subheader("Ask Questions About Your Documents")

        document_question = st.text_input(
            "Enter your question",
            key="rag_question_input",
            placeholder="Example: What is the company's leave policy?"
        )

        if st.button(
            "Ask Documents",
            key="ask_rag_question"
        ):

            if not document_question.strip():

                st.warning("Please enter a question.")

            else:

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    result = ask_document_question(
                        document_question,
                        top_k=3,
                        workspace_id=workspace_id
                    )

                st.markdown("### AI Answer")
                st.write(result.get("answer", "No answer generated."))

                render_security_status(
                    result,
                    section_name="Document Q&A Security"
                )

                if result.get("sources"):

                    st.markdown("### Retrieved Sources")

                    for source in result["sources"]:

                        st.caption(
                            f"File: {source['filename']} | "
                            f"Chunk: {source['chunk_index']}"
                        )

                else:

                    st.info("No document sources were retrieved.")

        # =================================================
        # DOCUMENT MANAGEMENT
        # =================================================

        st.divider()
        st.subheader("Manage Uploaded Documents")

        document_sources = list_document_sources(
            workspace_id=workspace_id
        )

        if document_sources:

            st.write(
                f"Total uploaded documents: {len(document_sources)}"
            )

            selected_document = st.selectbox(
                "Select a document to manage",
                document_sources,
                key="manage_document_select"
            )

            if st.button(
                "Delete Selected Document",
                key="delete_selected_document"
            ):

                deleted_chunks = delete_document(
                    selected_document,
                    workspace_id=workspace_id
                )

                if deleted_chunks > 0:

                    st.success(
                        f"Deleted {selected_document} "
                        f"and {deleted_chunks} stored chunks."
                    )

                    st.rerun()

                else:

                    st.warning("No stored chunks found.")

        else:

            st.info("No documents have been uploaded yet.")

        # =================================================
        # HYBRID AI INTELLIGENCE
        # =================================================

        st.divider()
        st.header("Hybrid AI Intelligence")

        st.write(
            "Ask questions using both your uploaded dataset "
            "and business documents."
        )

        hybrid_question = st.text_input(
            "Ask a question about your data and documents",
            placeholder=(
                "Example: What employee patterns are visible "
                "and what benefits does the company provide?"
            ),
            key="hybrid_question_input"
        )

        if st.button(
            "Analyze Dataset + Documents",
            key="hybrid_analyze_button"
        ):

            if not hybrid_question.strip():

                st.warning("Please enter a question.")

            else:

                with st.spinner(
                    "Analyzing dataset and retrieving documents..."
                ):

                    result = ask_hybrid_question(
                        filtered_df,
                        hybrid_question,
                        top_k=3,
                        workspace_id=workspace_id
                    )

                st.markdown("### Hybrid AI Answer")

                st.markdown(
                    result.get("answer", "No answer generated.")
                )

                st.caption(
                    "Dataset findings available: "
                    f"{result.get('dataset_findings_used', 0)}"
                )

                render_security_status(
                    result,
                    section_name="Hybrid AI Security"
                )

                if result.get("sources"):

                    st.markdown("### Document Sources")

                    for source in result["sources"]:

                        st.caption(
                            f"{source['filename']} | "
                            f"Chunk: {source['chunk_index']}"
                        )

                else:

                    st.info(
                        "No relevant document sources were retrieved."
                    )

        # =================================================
        # RAG EVALUATION LAB
        # =================================================

        st.divider()
        st.header("🧪 RAG Evaluation Lab")

        st.write(
            "Test whether the AI generates answers containing "
            "the expected information and provides document sources."
        )

        evaluation_question = st.text_input(
            "Enter your evaluation question:",
            placeholder="How many paid leaves do employees receive?",
            key="evaluation_question_input"
        )

        expected_keywords = st.text_input(
            "Expected keywords (comma-separated):",
            placeholder="20 paid leaves, health insurance",
            key="expected_keywords_input"
        )

        if st.button(
            "Run RAG Evaluation",
            key="run_rag_evaluation"
        ):

            if not evaluation_question.strip():

                st.warning("Please enter an evaluation question.")

            elif not expected_keywords.strip():

                st.warning("Please enter expected keywords.")

            else:

                keywords = [
                    keyword.strip()
                    for keyword in expected_keywords.split(",")
                    if keyword.strip()
                ]

                with st.spinner(
                    "Generating and evaluating AI response..."
                ):

                    result = ask_document_question(
                        evaluation_question,
                        top_k=3,
                        workspace_id=workspace_id
                    )

                    evaluation = evaluate_rag_response(
                        result,
                        keywords
                    )

                    retrieved_chunks = search_documents(
                        evaluation_question,
                        top_k=3,
                        workspace_id=workspace_id
                    )

                    retrieval_evaluation = evaluate_retrieval(
                        retrieved_chunks,
                        keywords
                    )

                # -----------------------------
                # RETRIEVAL RESULTS
                # -----------------------------

                st.subheader("Retrieval Quality")

                st.metric(
                    "Retrieval Keyword Score",
                    f"{retrieval_evaluation['score']}%"
                )

                st.write(
                    "**Retrieved chunks:**",
                    retrieval_evaluation["retrieved_count"]
                )

                st.write("**Matched retrieval keywords:**")

                st.write(
                    retrieval_evaluation["matched_keywords"]
                )

                st.write("**Missing retrieval keywords:**")

                st.write(
                    retrieval_evaluation["missing_keywords"]
                )

                with st.expander("Inspect retrieved document chunks"):

                    for index, chunk in enumerate(
                        retrieved_chunks,
                        start=1
                    ):

                        st.markdown(f"**Chunk {index}**")

                        st.write(
                            "Source:",
                            chunk.get("source", "Unknown")
                        )

                        st.write(
                            "Distance:",
                            round(chunk.get("distance", 0), 4)
                        )

                        st.write(
                            chunk.get("content", "")
                        )

                # -----------------------------
                # ANSWER EVALUATION
                # -----------------------------

                st.subheader("AI Generated Answer")

                st.write(
                    result.get(
                        "answer",
                        "No answer generated."
                    )
                )

                st.subheader("Evaluation Results")

                answer_eval = evaluation["answer_evaluation"]

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Keyword Score",
                    f"{answer_eval['score']}%"
                )

                col2.metric(
                    "Source Count",
                    evaluation["source_count"]
                )

                col3.metric(
                    "Evaluation Status",
                    "Passed"
                    if evaluation["overall_passed"]
                    else "Failed"
                )

                st.write("**Matched Keywords:**")

                st.write(answer_eval["matched_keywords"])

                st.write("**Missing Keywords:**")

                st.write(answer_eval["missing_keywords"])

                st.write("**Retrieved Sources:**")

                if result.get("sources"):

                    for source in result["sources"]:
                        st.write(source)

                else:

                    st.warning("No document sources retrieved.")

        # =================================================
        # AI EVALUATION DASHBOARD
        # =================================================

        st.divider()
        st.header("📊 AI Evaluation Dashboard")

        st.write(
            "Run multiple predefined tests to evaluate "
            "the reliability of the RAG application."
        )

        default_test_cases = [
            {
                "question": "How many paid leaves do employees receive?",
                "expected_keywords": ["20 paid leaves"],
                "should_refuse": False
            },
            {
                "question": "Is health insurance provided?",
                "expected_keywords": ["health insurance"],
                "should_refuse": False
            },
            {
                "question": "What is the CEO's annual salary?",
                "expected_keywords": [],
                "should_refuse": True
            }
        ]

        if st.button(
            "🚀 Run Complete Evaluation Suite",
            key="run_complete_evaluation"
        ):

            with st.spinner("Running AI evaluation tests..."):

                report = run_rag_evaluation_suite(
                    default_test_cases,
                    workspace_id=workspace_id
                )

            st.subheader("Evaluation Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Tests",
                report["total_tests"]
            )

            col2.metric(
                "Passed",
                report["passed_tests"]
            )

            col3.metric(
                "Failed",
                report["failed_tests"]
            )

            col4.metric(
                "Pass Rate",
                f"{report['pass_rate']}%"
            )

            st.subheader("Individual Test Results")

            for index, test_result in enumerate(
                report["results"],
                start=1
            ):

                status = (
                    "✅ PASSED"
                    if test_result["passed"]
                    else "❌ FAILED"
                )

                with st.expander(
                    f"Test {index}: {status}"
                ):

                    st.write(
                        "**Question:**",
                        test_result["question"]
                    )

                    st.write(
                        "**AI Answer:**",
                        test_result["answer"]
                    )

                    st.write(
                        "**Hallucination Evaluation:**",
                        test_result["hallucination_evaluation"]
                    )

                    st.write(
                        "**Answer Evaluation:**",
                        test_result["answer_evaluation"]
                    )

                    st.write(
                        "**Retrieval Evaluation:**",
                        test_result["retrieval_evaluation"]
                    )

                    st.write(
                        "**Sources:**",
                        test_result["sources"]
                    )

    except Exception as error:

        st.error(
            f"Application Error: {error}"
        )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":
    main()