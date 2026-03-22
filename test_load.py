# test_load.py

from forecasting.data_loader import SalesDataset

if __name__ == "__main__":
    dataset = SalesDataset(csv_path="data/sales_history.csv")
    df = dataset.load()
    print(df.head())
    print("\nNumber of rows:", len(df))
    print("Columns:", list(df.columns))
