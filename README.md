# Hybrid Sales Forecasting App

A small end-to-end Python forecasting project for a fictional distribution company.  
It loads historical sales from CSV, engineers time-based features, trains multiple forecasting models, compares them with validation, and forecasts the last two months of sales aggregated by product.

## Project Goal

The goal of this project is to demonstrate a clean forecasting pipeline using both classical machine learning and neural-network-based modelling.

The application:

- reads historical sales data from CSV
- prepares numerical features for modelling
- trains and compares several models
- selects the best model using validation RMSE
- forecasts a future horizon (last two months)
- compares predicted vs real sales in an aggregated business-friendly view

## Libraries Used

### pandas
Used for tabular data loading and preprocessing.

It is responsible for:
- reading the historical sales CSV into a DataFrame
- parsing and handling dates
- adding calendar features such as day of week, weekend flag, and month
- grouping forecast results by product for final reporting

### NumPy
Used for numerical arrays and evaluation.

It is responsible for:
- representing model inputs `X` and targets `y`
- passing numeric data into the models
- computing error metrics such as RMSE

### scikit-learn
Used for the main statistical forecasting model.

It is responsible for:
- training a `LinearRegression` model on structured business data
- providing a strong and interpretable benchmark for tabular forecasting

### PyTorch
Used for the neural network model.

It is responsible for:
- building a small feed-forward network for sales prediction
- training the model with mini-batches and optimization
- representing the non-linear side of the hybrid forecasting design

## Model Layer

The project includes four models:

- **MeanBaseline**  
  Predicts the average of historical sales for every case.  
  Used as a simple benchmark.

- **Linear Regression**  
  Learns a linear relationship between features and sales.  
  This is the main statistical model and the best-performing model in this project.

- **Torch MLP**  
  A small neural network built with PyTorch.  
  Used to experiment with a more flexible non-linear approach.

- **Ensemble**  
  Combines predictions from the linear regression and neural network models.  
  Demonstrates a hybrid forecasting design.

All models use the same simple interface:

- `fit(X, y)` → learn from history
- `predict(X)` → generate forecasts

## Technical Architecture

The project is organized into three layers:

### 1. Data and Feature Layer
Responsible for turning raw CSV data into model-ready numeric inputs.

Main responsibilities:
- load historical sales data
- parse and sort dates
- engineer time-based features
- convert DataFrames into `X` and `y`

### 2. Model Layer
Responsible for training and prediction.

Main responsibilities:
- define forecasting models
- expose a consistent `fit/predict` interface
- support both classical ML and neural networks
- allow hybrid ensembling

### 3. Orchestration Layer
Responsible for running the full workflow.

Main responsibilities:
- split data by time
- create train, validation, and forecast periods
- train and compare models
- select the best one
- retrain on full history
- forecast the final horizon
- save the aggregated summary

## Key Files

### `forecasting/data_loader.py`
Contains `SalesDataset`, which loads the CSV, parses the `date` column, sorts the data, and returns a clean DataFrame.

### `forecasting/features.py`
Contains:
- `add_time_features(df)` → adds `day_of_week`, `is_weekend`, and `month`
- `to_numpy_X_y(df)` → converts a DataFrame into NumPy arrays for modelling

### `forecasting/models/baseline.py`
Contains `MeanBaseline`.

### `forecasting/models/sklearn_models.py`
Contains `SklearnRegressorWrapper`, which wraps scikit-learn `LinearRegression`.

### `forecasting/models/torch_models.py`
Contains:
- `SalesMLP` → the PyTorch neural network
- `TorchRegressor` → wrapper that exposes `fit/predict`

### `forecasting/models/ensemble.py`
Contains `EnsembleRegressor`, which combines multiple models into one hybrid forecast.

### `run_forecasting.py`
Runs a model-comparison workflow on a train/test split and reports RMSE for all models.

### `run_forecast_two_months.py`
Runs the main forecasting workflow:
- uses all history except the last two months as training history
- creates a validation split inside that history
- selects the best model using validation RMSE
- retrains on full history
- forecasts the last two months
- aggregates results by product
- saves the summary CSV

## Functional Process Flow

1. Load historical sales CSV into a pandas DataFrame  
2. Add time-based features such as day of week, weekend, and month  
3. Split data into:
   - history period
   - forecast horizon (last two months)
4. Split history into:
   - training segment
   - validation segment
5. Convert each split into `X` and `y`
6. Train all models on training data
7. Evaluate all models on validation data using RMSE
8. Select the best-performing model
9. Retrain the best model on full history
10. Forecast the final two-month horizon
11. Aggregate real vs predicted sales by product
12. Save the final forecast summary as CSV

## Example Result

In the current version of the project, the linear regression model performs best on this synthetic dataset and is used as the final forecasting model for the two-month horizon.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate synthetic data:

```bash
python generate_data.py
```

Run model comparison:

```bash
python run_forecasting.py
```

Run the final two-month forecasting workflow:

```bash
python run_forecast_two_months.py
```

## Why This Project Is Useful

This project demonstrates:

- time-based data splitting for forecasting
- feature engineering for sales data
- model comparison and validation
- clean modular structure
- classical ML + neural network hybrid design
- business-style forecast reporting

## Future Improvements

Possible extensions include:

- adding more products, stores, or departments
- forecasting by store or department separately
- tuning the neural network hyperparameters
- adding more statistical models
- improving the ensemble weighting strategy
- exporting results to dashboards or APIs
