import polars as pl
import json
import os
from datetime import datetime
import numpy as np

def is_polars_dataframe(data):
    """
    Check if the provided data is a Polars DataFrame.
    
    Args:
        data: The data object to check.
        
    Returns:
        bool: True if data is a Polars DataFrame, False otherwise.
    """
    return isinstance(data, pl.DataFrame)

def load_data(file_path=None):
    """
    Load the main dataset from the default path or a custom path using Polars.
    
    Args:
        file_path (str, optional): Path to the dataset. If None, uses the default path.
        
    Returns:
        pl.DataFrame: The loaded dataset.
    """
    if file_path is None:
        file_path = os.path.join("data", "sites_env_threats.csv")
    
    try:
        # Use Polars to read CSV with automatic type inference
        df = pl.read_csv(file_path)
        
        # Normalize column names: lowercase and strip whitespace
        df = df.rename({col: col.strip().lower() for col in df.columns})
        
        # Convert timestamp to datetime
        df = df.with_columns(pl.col("timestamp").str.to_datetime())

        try:
            df = df.with_columns([pl.col("is_coastal").cast(pl.Int8)])
        except:
            print(f"Error: is_coastal is not included in data columns: {e}")
        
        return df
    except Exception as e:
        print(f"Error loading data with Polars: {e}")
        return None

def preprocess_data(df):
    """
    Preprocess the data for analysis using Polars.
    
    Args:
        df (pl.DataFrame): The dataset to preprocess.
        
    Returns:
        pl.DataFrame: The preprocessed dataset.
    """
    # Extract time-based features
    df_processed = df.with_columns([
        pl.col("timestamp").dt.day().alias("day"),
        pl.col("timestamp").dt.weekday().alias("day_of_week"),
        (pl.col("timestamp").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend")
    ])
    
    # Calculate time periods
    def get_time_period(hour):
        if 0 <= hour < 6:
            return 'Late Night'
        elif 6 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 18:
            return 'Afternoon'
        else:
            return 'Evening'
    
    df_processed = df_processed.with_columns([
        pl.col("hour").map_elements(get_time_period).alias("time_period")
    ])
    
    # Calculate season based on month
    def get_season(month):
        if 3 <= month <= 5:
            return 'Spring'
        elif 6 <= month <= 8:
            return 'Summer'
        elif 9 <= month <= 11:
            return 'Fall'
        else:
            return 'Winter'
    
    df_processed = df_processed.with_columns([
        pl.col("month").map_elements(get_season).alias("season")
    ])
    
    # Calculate ducting risk level based on domain knowledge (using polars expressions)
    risk_expr = (
        # Higher risk during late night/early morning (2-6 AM)
        (pl.when((pl.col("hour") >= 2) & (pl.col("hour") <= 6)).then(3).otherwise(1)) +
        # Higher risk in summer
        (pl.when(pl.col("season") == "Summer").then(3).otherwise(1)) +
        # Higher risk with specific frequency bands
        (pl.when(pl.col("frequency") == "TDD 2600").then(3)
          .when(pl.col("frequency") == "FDD L900").then(2)
          .otherwise(1)) +
        # Risk based on elevation (mid-elevation sites are most at risk)
        (pl.when((pl.col("elevation_feet") >= 500) & (pl.col("elevation_feet") <= 700)).then(3).otherwise(1))
    ) / 12.0
    
    df_processed = df_processed.with_columns([
        risk_expr.alias("ducting_risk_score")
    ])
    
    return df_processed

def convert_pandas_to_polars(pandas_df):
    """
    Convert a pandas DataFrame to a Polars DataFrame.
    
    Args:
        pandas_df (pd.DataFrame): The pandas DataFrame to convert.
        
    Returns:
        pl.DataFrame: The equivalent Polars DataFrame.
    """
    import pandas as pd
    
    # If input is already a Polars DataFrame, return it as is
    if isinstance(pandas_df, pl.DataFrame):
        return pandas_df
    
    try:
        return pl.from_pandas(pandas_df)
    except Exception as e:
        print(f"Error converting pandas DataFrame to Polars: {e}")
        return None

def convert_polars_to_pandas(polars_df):
    """
    Convert a Polars DataFrame to a pandas DataFrame.
    
    Args:
        polars_df (pl.DataFrame): The Polars DataFrame to convert.
        
    Returns:
        pd.DataFrame: The equivalent pandas DataFrame.
    """
    import pandas as pd
    
    # If input is already a pandas DataFrame, return it as is
    if isinstance(polars_df, pd.DataFrame):
        return polars_df
    
    try:
        # Convert to pandas
        pandas_df = polars_df.to_pandas()
        # Drop the column with an empty string name, if it exists
        if '' in pandas_df.columns:
            pandas_df.drop(columns=[''], inplace=True)
        
        # Handle timestamp columns for PyArrow compatibility
        for col in pandas_df.columns:
            if pd.api.types.is_datetime64_any_dtype(pandas_df[col]):
                # Convert timestamps to string to avoid PyArrow conversion issues
                pandas_df[col] = pandas_df[col].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        return pandas_df
    except Exception as e:
        print(f"Error converting Polars DataFrame to pandas: {e}")
        return None

def load_forecasts(file_path=None):
    """
    Load the forecast data from the default path or a custom path.
    
    Args:
        file_path (str, optional): Path to the forecast data. If None, uses the default path.
        
    Returns:
        dict: The loaded forecast data.
    """
    if file_path is None:
        file_path = os.path.join("data", "out_forecasts.json")
    
    try:
        with open(file_path, 'r') as f:
            forecasts = json.load(f)
        return forecasts
    except Exception as e:
        print(f"Error loading forecasts: {e}")
        return None

def group_by_stats(df, group_cols, agg_col, agg_funcs=None):
    """
    Perform efficient groupby operations with Polars.
    
    Args:
        df (pl.DataFrame): DataFrame to group
        group_cols (str or list): Column(s) to group by
        agg_col (str): Column to aggregate
        agg_funcs (list, optional): List of aggregation functions. Defaults to [mean].
        
    Returns:
        pl.DataFrame: Grouped and aggregated DataFrame
    """
    if agg_funcs is None:
        agg_funcs = ["mean"]
        
    agg_exprs = [getattr(pl.col(agg_col), func)().alias(f"{func}_{agg_col}") for func in agg_funcs]
    
    return df.group_by(group_cols).agg(agg_exprs)
