from src.analytics.tools import (
    get_dataset_overview,
    get_column_summary,
    get_numeric_statistics,
    get_category_counts,
    get_grouped_average,
    get_grouped_count
)

from src.analytics.chart_tools import (
    create_category_bar_chart,
    create_grouped_average_chart,
    create_histogram,
    create_correlation_heatmap
)


AVAILABLE_TOOLS = [

    {
        "type": "function",
        "function": {
            "name": "get_dataset_overview",
            "description": "Get dataset rows, columns, missing values and duplicates.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_column_summary",
            "description": "Get data type, unique values and missing values of a column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Exact dataset column name."
                    }
                },
                "required": ["column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_numeric_statistics",
            "description": "Calculate mean, median, minimum, maximum and sum of a numeric column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Exact numeric column name."
                    }
                },
                "required": ["column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_category_counts",
            "description": "Calculate frequency of categories in a column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Exact categorical column name."
                    }
                },
                "required": ["column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_grouped_average",
            "description": "Calculate average of a numeric column grouped by another column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string"
                    },
                    "value_column": {
                        "type": "string"
                    }
                },
                "required": ["group_column", "value_column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "get_grouped_count",
            "description": "Count records in each category of a column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string"
                    }
                },
                "required": ["group_column"]
            }
        }
    },

    # CHART TOOLS

    {
        "type": "function",
        "function": {
            "name": "create_category_bar_chart",
            "description": "Create a bar chart showing the count of records in each category. Use for questions asking to show or visualize category counts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category_column": {
                        "type": "string",
                        "description": "Exact categorical column name."
                    }
                },
                "required": ["category_column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "create_grouped_average_chart",
            "description": "Create a bar chart comparing the average of a numeric column across categories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string"
                    },
                    "value_column": {
                        "type": "string"
                    }
                },
                "required": ["group_column", "value_column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "create_histogram",
            "description": "Create a histogram showing the distribution of a numeric column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "numeric_column": {
                        "type": "string"
                    }
                },
                "required": ["numeric_column"]
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "create_correlation_heatmap",
            "description": "Create a correlation heatmap for all numeric columns.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


CHART_TOOLS = {
    "create_category_bar_chart",
    "create_grouped_average_chart",
    "create_histogram",
    "create_correlation_heatmap"
}


def execute_tool(tool_name, arguments, df):

    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments.")

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if tool_name == "get_dataset_overview":
        return get_dataset_overview(df)

    elif tool_name == "get_column_summary":
        return get_column_summary(
            df,
            arguments["column"]
        )

    elif tool_name == "get_numeric_statistics":
        return get_numeric_statistics(
            df,
            arguments["column"]
        )

    elif tool_name == "get_category_counts":
        return get_category_counts(
            df,
            arguments["column"]
        )

    elif tool_name == "get_grouped_average":
        return get_grouped_average(
            df,
            arguments["group_column"],
            arguments["value_column"]
        )

    elif tool_name == "get_grouped_count":
        return get_grouped_count(
            df,
            arguments["group_column"]
        )

    # CHART EXECUTION

    elif tool_name == "create_category_bar_chart":
        return create_category_bar_chart(
            df,
            arguments["category_column"]
        )

    elif tool_name == "create_grouped_average_chart":
        return create_grouped_average_chart(
            df,
            arguments["group_column"],
            arguments["value_column"]
        )

    elif tool_name == "create_histogram":
        return create_histogram(
            df,
            arguments["numeric_column"]
        )

    elif tool_name == "create_correlation_heatmap":
        return create_correlation_heatmap(df)

    else:
        raise ValueError(f"Tool not allowed: {tool_name}")