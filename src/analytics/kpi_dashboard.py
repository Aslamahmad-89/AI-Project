
import pandas as pd
import plotly.express as px


def calculate_hr_kpis(df):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    kpis = {}

    kpis["total_employees"] = len(df)

    if "Attrition" in df.columns:

        attrition_count = (
            df["Attrition"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("yes")
            .sum()
        )

        kpis["attrition_count"] = int(attrition_count)

        kpis["attrition_rate"] = round(
            (attrition_count / len(df)) * 100,
            2
        )

    if "MonthlyIncome" in df.columns:
        kpis["average_monthly_income"] = round(
            df["MonthlyIncome"].mean(), 2
        )

    if "Age" in df.columns:
        kpis["average_age"] = round(
            df["Age"].mean(), 2
        )

    if "JobSatisfaction" in df.columns:
        kpis["average_job_satisfaction"] = round(
            df["JobSatisfaction"].mean(), 2
        )

    return kpis


def department_attrition_chart(df):

    required = {"Department", "Attrition"}

    if not required.issubset(df.columns):
        return None

    chart_data = df.copy()

    chart_data["AttritionFlag"] = (
        chart_data["Attrition"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
    )

    summary = (
        chart_data.groupby("Department", dropna=False)
        .agg(
            total_employees=("AttritionFlag", "size"),
            attrition_count=("AttritionFlag", "sum")
        )
        .reset_index()
    )

    summary["attrition_rate"] = (
        summary["attrition_count"]
        / summary["total_employees"] * 100
    ).round(2)

    fig = px.bar(
        summary,
        x="Department",
        y="attrition_rate",
        text="attrition_rate",
        title="Department-wise Attrition Rate",
        labels={
            "attrition_rate": "Attrition Rate (%)",
            "Department": "Department"
        }
    )

    fig.update_layout(template="plotly_white")

    return fig


def gender_distribution_chart(df):

    if "Gender" not in df.columns:
        return None

    summary = (
        df["Gender"]
        .fillna("Missing")
        .value_counts()
        .reset_index()
    )

    summary.columns = ["Gender", "Employees"]

    fig = px.pie(
        summary,
        names="Gender",
        values="Employees",
        title="Employee Gender Distribution",
        hole=0.4
    )

    return fig


def job_role_income_chart(df):

    required = {"JobRole", "MonthlyIncome"}

    if not required.issubset(df.columns):
        return None

    summary = (
        df.groupby("JobRole", dropna=False)["MonthlyIncome"]
        .mean()
        .reset_index()
        .sort_values("MonthlyIncome", ascending=False)
    )

    fig = px.bar(
        summary,
        x="JobRole",
        y="MonthlyIncome",
        title="Average Monthly Income by Job Role",
        labels={
            "MonthlyIncome": "Average Monthly Income",
            "JobRole": "Job Role"
        }
    )

    fig.update_layout(template="plotly_white")

    return fig


def age_distribution_chart(df):

    if "Age" not in df.columns:
        return None

    fig = px.histogram(
        df,
        x="Age",
        nbins=20,
        title="Employee Age Distribution",
        labels={"Age": "Employee Age"}
    )

    fig.update_layout(template="plotly_white")

    return fig
