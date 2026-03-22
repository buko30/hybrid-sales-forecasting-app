# forecasting/data_loader.py

import pandas as pd

class SalesDataset:
    """
    Responsible for:
    - loading the sales_history.csv file with pandas
    - basic cleaning / parsing (like turning date strings into datetime)
    """

    def __init__(self, csv_path: str):
        # Remember where the CSV file is located
        self.csv_path = csv_path
        # We will store the loaded DataFrame here
        self.df = None

    def load(self) -> pd.DataFrame:
        """
        Load the CSV into a pandas DataFrame and do basic preprocessing.
        """
        # 1) Read CSV
        df = pd.read_csv(self.csv_path)

        # 2) Convert 'date' column from text to real datetime objects
        df["date"] = pd.to_datetime(df["date"])

        # 3) Sort by date, just to be safe
        df = df.sort_values("date").reset_index(drop=True)

        # Save inside the object
        self.df = df

        return df
