import pandas as pd
import json
import os
from datetime import datetime
import numpy as np
import logging

from paths import Paths
from .utils import best_jaccard_match

logger = logging.getLogger(__name__)

def load_data(file_path=None):
    """
    Load the main dataset from the default path or a custom path.
    
    Args:
        file_path (str, optional): Path to the dataset. If None, uses the default path.
        
    Returns:
        pd.DataFrame: The loaded dataset.
    """
    if file_path is None:
        file_path = os.path.join(Paths.DATA_DIR, Paths.DATA_FILE_NAME)
    
    try:
        df = pd.read_csv(file_path)
        # Normalize column names: lowercase and strip whitespace
        df.columns = [col.strip().lower() for col in df.columns]
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        try:
            df["is_coastal"] = df["is_coastal"].astype(int)
        except Exception as e:
            print(f"Error: is_coastal is not included in data columns: {e}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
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
        file_path = os.path.join(Paths.FORECASTS_OUTPUTS_DIR, Paths.FORECASTS_FILE_NAME)
    
    try:
        with open(file_path, 'r') as f:
            forecasts = json.load(f)
        return forecasts
    except Exception as e:
        logger.error(f"Error loading forecasts: {e}")
        return None

def load_knowledge_base(file_path=None):
    """
    Load the knowledge base from the default path or a custom path.
    
    Args:
        file_path (str, optional): Path to the knowledge base. If None, uses the default path.
        
    Returns:
        str: The content of the knowledge base.
    """
    if file_path is None:
        file_path = os.path.join(Paths.KB_RESOURCES_DIR, Paths.KB_FILE_NAME)
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            knowledge_base = f.read()
        return knowledge_base
    except Exception as e:
        logger.error(f"Error loading knowledge base: {e}")
        raise Exception(f"Error loading knowledge base: {e}")

def get_column_descriptions():
    """
    Get descriptions for each column in the dataset.
    If the descriptions file exists, load it; otherwise, return default descriptions.
    
    Returns:
        dict: Column names and their descriptions.
    """
    descriptions_file = os.path.join(Paths.OUTPUTS_DIR, Paths.DATA_COL_DESC_FILE)
    
    if os.path.exists(descriptions_file):
        with open(descriptions_file, 'r') as f:
            return json.load(f)
    else:
        # Default descriptions
        return {
            "timestamp": "Date and time of the observation",
            "site_id": "Unique identifier for the cell tower site",
            "is_coastal": "Boolean indicator if the site is in a coastal area",
            "sector": "Antenna sector number (typically 1-3)",
            "frequency": "Radio frequency band used by the sector",
            "month": "Month of the year (1-12)",
            "hour": "Hour of the day (0-23)",
            "latitude": "Geographic latitude of the site",
            "longitude": "Geographic longitude of the site",
            "elevation_feet": "Elevation of the site in feet above sea level",
            "azimuth": "Direction the antenna sector is pointing (degrees)",
            "temperature_c": "Temperature in Celsius",
            "humidity_percent": "Relative humidity percentage",
            "wind_speed_mps": "Wind speed in meters per second",
            "wind_direction_deg": "Wind direction in degrees",
            "ducting_likelihood": "Binary indicator of atmospheric ducting (0=no, 1=yes)",
            "ul_interference": "Uplink interference level in dBm",
            "cdr": "Call Drop Rate (0-1)"
        }

def save_column_descriptions(descriptions):
    """
    Save column descriptions to a JSON file.
    
    Args:
        descriptions (dict): Column descriptions to save.
        
    Returns:
        bool: True if successful, False otherwise.
    """
    # os.makedirs(os.path.join("src", "data"), exist_ok=True)
    file_path = os.path.join(Paths.OUTPUTS_DIR, Paths.DATA_COL_DESC_FILE)
    
    try:
        with open(file_path, 'w') as f:
            json.dump(descriptions, f, indent=4)
        return True
    except Exception as e:
        print(f"Error saving column descriptions: {e}")
        return False

def preprocess_data(df):
    """
    Preprocess the data for analysis.
    
    Args:
        df (pd.DataFrame): The dataset to preprocess.
        
    Returns:
        pd.DataFrame: The preprocessed dataset.
    """
    # Make a copy to avoid modifying the original
    df_processed = df.copy()
    
    # Extract time-based features
    df_processed['day'] = df_processed['timestamp'].dt.day
    df_processed['day_of_week'] = df_processed['timestamp'].dt.dayofweek
    df_processed['is_weekend'] = df_processed['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    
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
    
    df_processed['time_period'] = df_processed['hour'].apply(get_time_period)
    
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
    
    df_processed['season'] = df_processed['month'].apply(get_season)
    
    # Calculate ducting risk level based on domain knowledge
    def calculate_ducting_risk(row):
        # Higher risk during late night/early morning (2-6 AM)
        time_risk = 3 if 2 <= row['hour'] <= 6 else 1
        
        # Higher risk in summer
        season_risk = 3 if row['season'] == 'Summer' else 1
        
        # Higher risk with specific frequency bands (from knowledge base)
        freq_risk = 3 if row['frequency'] == 'TDD 2600' else (2 if row['frequency'] == 'FDD L900' else 1)
        
        # Risk based on elevation (mid-elevation sites are most at risk)
        elevation_risk = 3 if 500 <= row['elevation_feet'] <= 700 else 1
        
        # Combined risk score (max of 12)
        risk_score = (time_risk + season_risk + freq_risk + elevation_risk) / 12
        
        return risk_score
    
    df_processed['ducting_risk_score'] = df_processed.apply(calculate_ducting_risk, axis=1)
    
    return df_processed

def map_city_to_site(forecasts, sites_df):
    """
    Map cities in the forecast data to the nearest sites in the sites dataset.
    
    Args:
        forecasts (dict): The forecast data.
        sites_df (pd.DataFrame): The sites dataset.
        
    Returns:
        dict: Mapping of cities to site IDs.
    """
    city_to_site = {}
    site_coordinates = {}
    
    # Extract unique sites and their coordinates
    for site_id, lat, lon in sites_df[['site_id', 'latitude', 'longitude']].drop_duplicates().values:
        site_coordinates[site_id] = (lat, lon)
    
    # Map cities to sites based on geographic proximity
    # For this POC, we'll use a simple mapping based on the city name/prefix in the site_id
    for city in forecasts.keys():
        city_upper = city.upper()
        matching_sites = [site_id for site_id in site_coordinates.keys() if city_upper in site_id]
        
        if matching_sites:
            city_to_site[city] = matching_sites
        else:
            # Proximity using Jaccard metric
            match_id, similarity_score = best_jaccard_match(city, list(site_coordinates.keys()))
            city_to_site[city] = [match_id]

            # # If no direct match, we could implement a more complex proximity algorithm
            # # For now, we'll just assign the first site as a fallback
            # city_to_site[city] = [list(site_coordinates.keys())[0]]
    
    return city_to_site

def convert_forecast_units(forecasts):
    """
    Convert units in forecast data to match the format used in the main dataset.
    
    Args:
        forecasts (dict): The forecast data with potentially different units.
        
    Returns:
        dict: The forecast data with standardized units.
    """
    converted_forecasts = {}
    
    for city, forecast_data in forecasts.items():
        converted_forecasts[city] = []
        
        for forecast_period in forecast_data:
            converted_period = []
            
            for forecast_hour in forecast_period:
                converted_hour = forecast_hour.copy()
                
                # Convert wind speed from km/h to m/s if needed
                if 'wind_speed_kmph' in converted_hour:
                    converted_hour['wind_speed_mps'] = converted_hour.pop('wind_speed_kmph') / 3.6
                
                converted_period.append(converted_hour)
            
            converted_forecasts[city].append(converted_period)
    
    return converted_forecasts
