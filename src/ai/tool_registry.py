from src.analytics.tools import (
    get_dataset_overview,
    get_column_summary,
    get_numeric_statistics,
    get_category_counts,
    get_grouped_average,
    get_grouped_count
)


# Tools available to the AI model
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
                        "description": "Name of the dataset column."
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
                        "description": "Name of a numeric column."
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
            "description": "Calculate the frequency of categories in a column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Name of a categorical column."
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
            "description": "Calculate the average of a numeric column grouped by another column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string",
                        "description": "Column used to group the data."
                    },
                    "value_column": {
                        "type": "string",
                        "description": "Numeric column whose average is calculated."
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
            "description": "Count records in each category of a column and sort by count descending.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string",
                        "description": "Column used for grouping and counting records."
                    }
                },
                "required": ["group_column"]
            }
        }
    }
]


# Only these approved functions can be executed
def execute_tool(tool_name, arguments, df):

    if not isinstance(arguments, dict):
        raise ValueError("Invalid tool arguments.")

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

    else:
        raise ValueError(f"Tool not allowed: {tool_name}")
