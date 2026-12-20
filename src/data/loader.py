
import pandas as pd


def load_dataset(uploaded_file):
    """
    Load a CSV or Excel file into a Pandas DataFrame.

    Args:
        uploaded_file: Uploaded CSV or XLSX file.

    Returns:
        pandas.DataFrame
    """

    file_name = uploaded_file.name.lower()

    try:

        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif file_name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)

        else:
            raise ValueError(
                "Unsupported file format. Upload CSV or XLSX."
            )

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")

        if len(df.columns) == 0:
            raise ValueError("No columns found in the dataset.")

        return df

    except Exception as error:

        raise ValueError(
            f"Dataset loading failed: {error}"
        ) from error
