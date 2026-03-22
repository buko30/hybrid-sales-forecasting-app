# generate_data.py
import numpy as np
import pandas as pd

PRODUCT_INFO = {
    101: {"name": "Sparkling Water 0.5L", "base_demand": 20},
    102: {"name": "Orange Juice 1L",      "base_demand": 35},
    103: {"name": "Potato Chips 200g",    "base_demand": 15},
    104: {"name": "Chocolate Bar 100g",   "base_demand": 40},
    105: {"name": "Pasta 500g",           "base_demand": 25},
}


def generate_sales_data():
    # Make results reproducible (same random numbers every time)
    np.random.seed(42)

    # We create 2 years of daily data
    dates = pd.date_range(start="2022-01-01", end="2023-12-31", freq="D")

    stores = [1, 2]            # 2 stores
    departments = [10, 20]     # 2 departments
    products = [101, 102, 103, 104, 105]  # 5 products

    rows = []

    for date in dates:
        day_of_week = date.weekday()  # Monday=0, Sunday=6
        is_weekend = 1 if day_of_week >= 5 else 0

        for store in stores:
            for dept in departments:
                for product in products:
                    # base demand per product (just some different levels)
                    # get product info
                    info = PRODUCT_INFO[product]
                    base_demand = info["base_demand"]
                    product_name = info["name"]


                    # simple seasonality: higher on weekends
                    weekend_multiplier = 1.3 if is_weekend else 1.0

                    # small upward trend over time
                    days_since_start = (date - dates[0]).days
                    trend = 1 + days_since_start * 0.0005  # grows slowly

                    # random promo flag (10% chance)
                    import random
                    promo = 1 if random.random() < 0.1 else 0
                    promo_multiplier = 1.5 if promo == 1 else 1.0

                    # price varies a bit
                    base_price = 10 + (product - 101)  # 10,11,12,13,14
                    price = base_price + np.random.normal(0, 0.5)

                    # final expected demand (before noise)
                    expected_sales = base_demand * weekend_multiplier * trend * promo_multiplier

                    # add randomness: Poisson for count data
                    sales_units = np.random.poisson(lam=max(expected_sales, 1))

                    # stock (just a fictional value)
                    stock = sales_units + np.random.randint(0, 20)

                    rows.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "store_id": store,
                    "department_id": dept,
                    "product_id": product,
                    "product_name": product_name,   # NEW
                    "price": round(price, 2),
                    "promo": promo,
                    "stock": stock,
                    "sales_units": sales_units
                    })


    df = pd.DataFrame(rows)
    return df

if __name__ == "__main__":
    df = generate_sales_data()
    print(df.head())  # show first few rows in terminal
    df.to_csv("data/sales_history.csv", index=False)
    print("Saved to data/sales_history.csv")
