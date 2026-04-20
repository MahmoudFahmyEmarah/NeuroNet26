import streamlit as st
import warnings

# Filter out the pandas FutureWarning about groupby
warnings.filterwarnings(
    "ignore",
    message="When grouping with a length-1 list-like, you will need to pass a length-1 tuple",
    category=FutureWarning
)

import pandas as pd
import polars as pl
import os
from dotenv import load_dotenv
import json
import io
import time
from datetime import datetime
import numpy as np
import logging

log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(log_dir, "app.log")),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Import tab modules
from src.ui_streamlit.data_overview import data_overview_tab
from src.ui_streamlit.time_series import time_series_analysis_tab
from src.ui_streamlit.risk_analysis import risk_analysis_tab
from src.ui_streamlit.remediation import remediation_recommendations_tab
from src.ui_streamlit.exploratory_data_analysis import exploratory_data_analysis_tab

# Import forecasting function
from src.weather_forecast.get_accu_forecasts import get_forecasts

# Import Polars utilities
from src.utils.polars_utils import load_data as load_data_polars
from src.utils.polars_utils import convert_polars_to_pandas, convert_pandas_to_polars, is_polars_dataframe

from paths import Paths

# Set page configuration
st.set_page_config(
    page_title="Environmental Threat Impact Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #34495e;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 5px 5px 0px 0px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4c9aff;
        color: white;
    }
    .card {
        border-radius: 5px;
        padding: 20px;
        background-color: #f8f9fa;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
    }
    .risk-high {
        border-left: 5px solid red;
    }
    .risk-medium {
        border-left: 5px solid orange;
    }
    .risk-low {
        border-left: 5px solid green;
    }
    .performance-metric {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 10px;
        margin-bottom: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    [data-testid="stSidebar"] {
        background-color: #ebfff5;  /* Change this to any color */
    }
    /* Active tab styling */
    button[data-baseweb="tab"] {
        color: black;
        background-color: #6dede0;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #134742;  /* Highlight color for selected tab */
        color: white;
    }
    button[data-baseweb="tab"] {
        padding: 5px 10px !important;  /* Top/Bottom: 16px, Left/Right: 32px */
        font-size: 18px !important;
    }

    /* Optional: adjust the space around the entire tab list */
    div[data-baseweb="tab-list"] {
        padding: 5px 0px !important;
    }
    /* Style for file uploader inside sidebar */
    section[data-testid="stSidebar"] .stFileUploader {
        background-color: #134742;  /* Dark background */
        border-radius: 8px;
        padding: 10px;
        color: white;
    }

    section[data-testid="stSidebar"] .stFileUploader label {
        color: white;  /* Label text color */

    }

    section[data-testid="stSidebar"] .stFileUploader > div {
        border: 1px solid #90caf9;
        border-radius: 6px;
    }

    /* Style the "Run Forecasting" button */
    button[kind="secondary"] {
        background-color: #134742 !important;
        color: white !important;
        border: none !important;
        border-radius: 6px;
        padding: 10px 16px;
        font-weight: bold;
        font-size: 15px;
    }

    button[kind="secondary"]:hover {
        background-color: #2d756e !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for performance tracking
if 'performance_metrics' not in st.session_state:
    st.session_state.performance_metrics = {
        'data_load_time': 0,
        'preprocessing_time': 0,
        'memory_usage_mb': 0,
        'record_count': 0,
        'last_operation_time': 0,
        'operation_name': ''
    }

def preprocess_data(data):
    """
    Preprocess the dataframe, adding derived features efficiently with Polars.
    
    Args:
        data (pl.DataFrame): The DataFrame to preprocess.
        
    Returns:
        pl.DataFrame: The processed DataFrame.
    """
    start_time = time.time()
    
    # Ensure we're working with a Polars DataFrame
    if not is_polars_dataframe(data):
        data = convert_pandas_to_polars(data)
    
    # Add derived columns using Polars expressions for better performance
    data = data.with_columns([
        pl.col("timestamp").dt.hour().alias("hour"),
        pl.col("timestamp").dt.month().alias("month"),
        pl.col("timestamp").dt.weekday().alias("day_of_week")
    ])
    
    # Add season column
    data = data.with_columns([
        pl.when(pl.col("month").is_in([12, 1, 2]))
        .then(pl.lit("Winter"))
        .when(pl.col("month").is_in([3, 4, 5]))
        .then(pl.lit("Spring"))
        .when(pl.col("month").is_in([6, 7, 8]))
        .then(pl.lit("Summer"))
        .otherwise(pl.lit("Fall"))
        .alias("season")
    ])
    
    # Update performance metrics
    st.session_state.performance_metrics['preprocessing_time'] = time.time() - start_time
    
    return data

def main():
    # Application header
    st.markdown('<h1 class="main-header">🛡️ Environmental Threat Impact Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="sub-header">Ducting Effect Analysis & Mitigation</h2>', unsafe_allow_html=True)
    

    # Sidebar for global controls
    with st.sidebar:
        st.image(os.path.join(Paths.ASSETS_DIR, "qeema.png"), width=85)

        st.title("⚙️ Controls")
        # ======================
        # Data Upload Section
        # ======================
        st.header("📂 Data Input")

        uploaded_file = st.file_uploader("Upload your own dataset (CSV)", type="csv")

        st.markdown("---")

        # ======================
        # Forecast Loading Section
        # ======================
        st.header("🌦️ Forecast Options")

        st.subheader("Option 1: Run Built-in Forecasting")

        uploaded_forecast = None
        if st.button("▶️ Run Forecasting"):
            with st.spinner("Fetching weather forecasts..."):
                forecast_result = get_forecasts()
            if forecast_result:
                try:
                    with open(os.path.join(Paths.FORECASTS_OUTPUTS_DIR, "accu_weather_forecasts.json"), "r") as f:
                        forecast_text = f.read()
                        # Convert to file-like object
                        uploaded_forecast = io.BytesIO(forecast_text.encode("utf-8"))
                        st.success("✅ Forecasting data is loaded successfully")
                except Exception as e:
                    st.error(f"❌ Failed to load forecast file: {e}")
            else:
                st.warning("⚠️ Live forecasting is not available in this environment (requires browser). Please use Option 2 to upload a forecast file instead.")

        st.markdown("**OR**")

        st.subheader("Option 2: Upload Custom Forecast File")
        uploaded_file_forecast = st.file_uploader("Upload custom forecast (JSON)", type="json")
        if uploaded_file_forecast is not None:
            uploaded_forecast = uploaded_file_forecast
            st.success("✅ Custom forecast file loaded successfully")

        st.markdown("---")

        # ======================
        # Utility Buttons
        # ======================
        # Add a refresh button
        refresh_data = st.button("Refresh Data")

        st.markdown("---")
        
        # About section
        st.header("ℹ️ About")
        st.markdown("""
        **Environmental Threat Impact Prediction** is an AI-powered tool that analyzes weather data to predict and mitigate ducting effects on mobile networks.
        
        - Identifies at-risk network elements
        - Provides tailored remediation strategies
        - Helps maintain service continuity
        """)
        
        st.markdown("---")
        
        # Credits section
        st.caption("© 2025 TMF")
    

    # Main tabs
    tabs = st.tabs([
        "🏠 Home",
        "📊 Data Overview", 
        "🔍 Exploratory Data Analysis", 
        "📈 Time Series Analysis", 
        "⚠️ Risk Analysis",
        "🔧 Remediation"
    ])
    

    # Initialize or refresh data
    data_polars = None
    if 'data_polars' not in st.session_state or refresh_data:
        # Track loading time
        start_time = time.time()
        
        if uploaded_file:
            try:
                # For uploaded files, we'll read directly with Polars
                data_polars = pl.read_csv(uploaded_file)
                # Normalize column names: lowercase and strip whitespace
                data_polars = data_polars.rename({col: col.strip().lower() for col in data_polars.columns})
                data_polars = data_polars.with_columns(pl.col("timestamp").str.to_datetime())
                try:
                    data_polars = data_polars.with_columns([pl.col("is_coastal").cast(pl.Int8)])
                except:
                    st.error(f"is_coastal is not included in data columns: {e}")
                st.success("Custom dataset loaded successfully with Polars!")
            except Exception as e:
                st.error(f"Error loading uploaded file with Polars: {e}")
                try:
                    # Fall back to pandas if Polars fails
                    pandas_df = pd.read_csv(uploaded_file)
                    # Normalize column names: lowercase and strip whitespace
                    pandas_df.columns = [col.strip().lower() for col in pandas_df.columns]
                    pandas_df['timestamp'] = pd.to_datetime(pandas_df['timestamp'])
                    try:
                        pandas_df["is_coastal"] = pandas_df["is_coastal"].astype(int)
                    except:
                        st.error(f"is_coastal is not included in data columns: {e}")
                    data_polars = convert_pandas_to_polars(pandas_df)
                    st.warning("Loaded with pandas and converted to Polars due to compatibility issues.")
                except Exception as e2:
                    st.error(f"Error loading file: {e2}")
        else:
            # Use our polars utility function
            try:
                data_polars = load_data_polars()
                if data_polars is None:
                    st.error("Failed to load default dataset. Please check the file path.")
            except Exception as e:
                st.error(f"Error loading default dataset: {e}")
        
        # Update loading time metric
        load_time = time.time() - start_time
        st.session_state.performance_metrics['data_load_time'] = load_time
        
        # Preprocess data if it was loaded successfully
        if data_polars is not None:
            # Apply preprocessing
            data_polars = preprocess_data(data_polars)
            
            # Update memory usage and record count metrics
            st.session_state.performance_metrics['memory_usage_mb'] = data_polars.estimated_size('mb')
            st.session_state.performance_metrics['record_count'] = data_polars.shape[0]
            
            # Store in session state
            st.session_state.data_polars = data_polars
    else:
        # Use cached data
        data_polars = st.session_state.data_polars
    
    # Home tab content
    with tabs[0]:
        # Create a two-column layout for the home page
        col1, col2 = st.columns([3, 2])
        
        with col1:
            # st.markdown("## Environmental Threat Impact Prediction")
            st.markdown("""
            ### Predictive Analysis for Mobile Network Protection
            
            This application provides comprehensive analysis and prediction of atmospheric ducting effects on mobile networks. 
            
            #### Key Features:
            
            - **Comprehensive Visualization**: Interactive charts and maps to identify risk patterns
            - **AI-Powered Analysis**: Leverages LLMs for insightful ducting analysis
            - **Custom Remediation**: Tailored solutions based on site configurations
            
            #### How to Use:
            
            1. Use the sidebar to upload your own data or use our provided dataset
            2. Navigate through the tabs to explore different analyses
            3. Get AI-powered insights and remediation recommendations
            
            #### Benefits:
            
            - Early detection of potential interference events
            - Proactive network optimization
            - Reduced customer complaints and service disruptions
            """)
        
        with col2:
            # Display imagery related to ducting
            st.image(os.path.join(Paths.ASSETS_DIR, "ducting_2.jpeg"), caption="Atmospheric Ducting Effect")
            
            # Show ducting effect explanation
            st.markdown("### Ducting Effect Explained")
            st.markdown("""
            During specific weather conditions (high temperature, humidity, low wind speed), a ducting layer forms in the atmosphere.
            
            This layer acts like a waveguide, allowing radio signals to travel hundreds of kilometers beyond their normal range, causing interference between distant cell sites.
            
            The interference pattern varies by:
            - Time of day (worst between 2 AM and 6 AM)
            - Season (more common in summer)
            - Frequency band (TDD 2600 most affected)
            - Sector orientation (aligned with ducting direction)
            """)
            
            # # Add a "Get Started" button
            # st.markdown("### Get Started")
            # tabs_dict = {0: "Home", 1: "Data Overview", 2: "Exploratory Data Analysis", 3: "Time Series Analysis", 4: "Risk Analysis", 5: "Remediation"}
            
            # selected_tab = st.selectbox("Select a section to explore:", 
            #                            options=list(range(1, 6)),
            #                            format_func=lambda x: tabs_dict[x])
            
            # if st.button("Go to Selected Section"):
            #     st.session_state.active_tab = selected_tab
    


    # Data Overview tab
    with tabs[1]:
        if data_polars is not None:
            # Time the operation
            start_time = time.time()
            
            # Pass the Polars dataframe directly
            data_overview_tab(data_polars, uploaded_file)
            
            # Update performance metrics
            tab_time = time.time() - start_time
            st.session_state.performance_metrics['last_operation_time'] = tab_time
            st.session_state.performance_metrics['operation_name'] = 'Data Overview'
        else:
            st.warning("Please load data first to view the Data Overview.")
    

    # Exploratory Data Analysis tab
    with tabs[2]:
        if data_polars is not None:
            # Time the operation
            start_time = time.time()
            
            # Pass the Polars dataframe directly
            exploratory_data_analysis_tab(data_polars)
            
            # Update performance metrics
            tab_time = time.time() - start_time
            st.session_state.performance_metrics['last_operation_time'] = tab_time
            st.session_state.performance_metrics['operation_name'] = 'Exploratory Data Analysis'
        else:
            st.warning("Please load data first to view the Exploratory Data Analysis.")
    

    # Time Series Analysis tab
    with tabs[3]:
        if data_polars is not None:
            # Time the operation
            start_time = time.time()
            
            # Pass the Polars dataframe directly
            time_series_analysis_tab(data_polars)
            
            # Update performance metrics
            tab_time = time.time() - start_time
            st.session_state.performance_metrics['last_operation_time'] = tab_time
            st.session_state.performance_metrics['operation_name'] = 'Time Series Analysis'
        else:
            st.warning("Please load data first to view the Time Series Analysis.")
    

    # Risk Analysis tab
    with tabs[4]:
        if data_polars is not None:
            # Time the operation
            start_time = time.time()
            
            # Pass the Polars dataframe directly
            risk_analysis_tab(data_polars)
            
            # Update performance metrics
            tab_time = time.time() - start_time
            st.session_state.performance_metrics['last_operation_time'] = tab_time
            st.session_state.performance_metrics['operation_name'] = 'Risk Analysis'
        else:
            st.warning("Please load data first to view the Risk Analysis.")
            

    # Remediation Recommendations tab
    with tabs[5]:
        if data_polars is not None:
            # Time the operation
            start_time = time.time()
            
            # Convert to pandas if needed for compatibility
            pandas_data = data_polars
            if is_polars_dataframe(data_polars):
                pandas_data = convert_polars_to_pandas(data_polars)
                
            remediation_recommendations_tab(pandas_data, uploaded_forecast)
            
            # Update performance metrics
            tab_time = time.time() - start_time
            st.session_state.performance_metrics['last_operation_time'] = tab_time
            st.session_state.performance_metrics['operation_name'] = 'Remediation Recommendations'
        else:
            st.warning("Please load data first to view the Remediation Recommendations.")

if __name__ == "__main__":
    main()
