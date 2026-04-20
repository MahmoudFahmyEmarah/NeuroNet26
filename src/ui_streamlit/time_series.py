import streamlit as st
import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm
from datetime import datetime, timedelta
import io
import base64
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

from src.ui_utils.visualization_utils import plot_time_series
from src.utils.polars_utils import convert_polars_to_pandas, convert_pandas_to_polars

# Load environment variables
load_dotenv()

def is_polars_dataframe(data):
    """Check if the dataframe is a Polars DataFrame."""
    return isinstance(data, pl.DataFrame)

def get_insights_from_llm(data, site_id, llm_model="openai"):
    """
    Get insights on time series data from an LLM.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset to analyze.
        site_id (str): The ID of the site being analyzed.
        llm_model (str): The LLM model to use ('openai' or 'gemini').
        
    Returns:
        str: The insights from the LLM.
    """
    # Initialize LLM
    if llm_model == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return "OpenAI API key not found in environment variables."
        
        llm = ChatOpenAI(
            model="gpt-4.1",
            temperature=0.2,
            api_key=api_key
        )
    elif llm_model == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return "Gemini API key not found in environment variables."
        
        genai.configure(api_key=api_key)
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.2,
            google_api_key=api_key
        )
    else:
        return f"Unsupported LLM model: {llm_model}."
    
    # Make sure we have pandas DataFrame for consistent processing
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
        
    # Filter data for the specified site if provided
    if site_id != "All Sites":
        site_data = pandas_data[pandas_data['site_id'] == site_id]
    else:
        site_data = pandas_data
    
    # Prepare summary statistics for the prompt
    ducting_by_hour = site_data.groupby('hour')['ducting_likelihood'].mean().reset_index()
    ducting_by_hour = ducting_by_hour.sort_values('ducting_likelihood', ascending=False).head(5)
    ducting_by_hour_str = ducting_by_hour.to_string(index=False)
    
    ducting_by_month = site_data.groupby('month')['ducting_likelihood'].mean().reset_index()
    ducting_by_month = ducting_by_month.sort_values('ducting_likelihood', ascending=False).head(5)
    ducting_by_month_str = ducting_by_month.to_string(index=False)
    
    # Create prompt template
    template = """
    You are an expert in telecommunications network performance and atmospheric physics, specifically focused on analyzing time series data related to atmospheric ducting effects on mobile networks.
    
    Here are some time series statistics for a mobile network site {site_id}:
    
    Hours with highest average ducting likelihood:
    {ducting_by_hour}
    
    Months with highest average ducting likelihood:
    {ducting_by_month}
    
    Average ducting likelihood: {avg_ducting}
    Average UL interference: {avg_interference} dBm
    Average CDR (Call Drop Rate): {avg_cdr}
    
    Based on this data and your knowledge of atmospheric ducting phenomena, provide a concise, insightful analysis of:
    
    1. The temporal patterns and potential reasons behind them
    2. How these patterns relate to known atmospheric ducting physics
    3. Any notable seasonal or daily cycles that appear in the data
    4. Recommendations for further time series analysis that might reveal additional patterns
    5. How these insights could inform network optimization strategies
    
    Please be specific about the time periods most affected by ducting and why those patterns emerge based on atmospheric science.
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    try:
        chain = prompt | llm
        response = chain.invoke({
            "site_id": site_id,
            "ducting_by_hour": ducting_by_hour_str,
            "ducting_by_month": ducting_by_month_str,
            "avg_ducting": f"{site_data['ducting_likelihood'].mean():.4f}",
            "avg_interference": f"{site_data['ul_interference'].mean():.2f}",
            "avg_cdr": f"{site_data['cdr'].mean():.4f}"
        })
        
        # Extract content based on model type
        if llm_model == "openai":
            insights = response.content
        else:
            insights = response.text
            
        return insights
    except Exception as e:
        return f"Error generating insights: {e}"

def time_series_analysis_tab(data):
    """
    Render the Time Series Analysis tab in the Streamlit app.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset to analyze.
    """
    st.header("📈 Time Series Analysis")
    
    if data is None:
        st.error("No data available for analysis. Please check the Data Overview tab.")
        return
    
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
        pandas_data["timestamp"] = pd.to_datetime(pandas_data["timestamp"])
    
    # Site selection
    st.subheader("Select Site for Analysis")
    
    if 'site_id' in list(pandas_data.columns):
        # Get unique site IDs
        site_ids = sorted(pandas_data['site_id'].unique().tolist())
        
        if not site_ids:
            st.warning("No site data available for analysis.")
            return
        
        # Default to the first site
        default_index = 0
        
        # Create site selection dropdown
        selected_site = st.selectbox(
            "Select a site to analyze:",
            options=site_ids,
            index=default_index,
            help="Select a specific site to view its time series patterns"
        )
        
        # Filter data for selected site
        site_data = pandas_data[pandas_data['site_id'] == selected_site]
        
        # Convert to polars if the original data was polars
        site_data_pl = site_data
        if is_polars_dataframe(data):
            site_data_pl = convert_pandas_to_polars(site_data)
            
        st.write(f"Showing time series analysis for site: **{selected_site}**")
    else:
        st.error("Site ID column not found in the dataset.")
        return
    
    # Create metric selector
    metric = st.selectbox(
        "Select Metric to Analyze",
        ["ducting_likelihood", "ul_interference", "cdr"],
        format_func=lambda x: {
            "ducting_likelihood": "Ducting Likelihood",
            "ul_interference": "UL Interference",
            "cdr": "Call Drop Rate (CDR)"
        }[x]
    )

    # Get min and max dates
    min_date = pandas_data['timestamp'].min().date()
    max_date = pandas_data['timestamp'].max().date()
    # Date range input
    start_date, end_date = st.date_input(
        "Select date range:",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    # Filter the DataFrame
    site_data = pandas_data[(pandas_data['timestamp'].dt.date >= start_date) & (pandas_data['timestamp'].dt.date <= end_date)]

    # Convert to polars if the original data was polars
    site_data_pl = site_data
    if is_polars_dataframe(data):
        site_data_pl = convert_pandas_to_polars(site_data)
    
    # Time Series Plot
    st.subheader(f"Time Series Analysis")
    
    # If All Sites is selected, we need to aggregate the data
    if selected_site == "All Sites":
        # Use Polars for efficient aggregation if available
        if is_polars_dataframe(data):
            # Group by timestamp with Polars for better performance
            agg_data_pl = data.group_by("timestamp").agg(pl.col(metric).mean())
            agg_data = convert_polars_to_pandas(agg_data_pl)
        else:
            # Group by timestamp and calculate mean of the selected metric
            agg_data = pandas_data.groupby('timestamp')[metric].mean().reset_index()
        
        # Create time series plot
        fig = px.line(
            agg_data, 
            x='timestamp', 
            y=metric,
            title=f"{metric.replace('_', ' ').title()} Over Time (Aggregated Across All Sites)",
            labels={
                'timestamp': 'Time', 
                metric: {
                    "ducting_likelihood": "Ducting Likelihood",
                    "ul_interference": "UL Interference (dBm)",
                    "cdr": "Call Drop Rate"
                }[metric]
            }
        )
    else:
        # Use the visualization utility for individual sites
        fig = plot_time_series(site_data_pl, metric=metric)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Time patterns analysis
    st.subheader("Temporal Patterns Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Hourly pattern - use Polars for efficient groupby if available
        if is_polars_dataframe(data) and selected_site != "All Sites":
            hourly_data_pl = site_data_pl.group_by("hour").agg(pl.col(metric).mean())
            hourly_data = convert_polars_to_pandas(hourly_data_pl)
            hourly_data = hourly_data.sort_values(by="hour")
        else:
            hourly_data = site_data.groupby('hour')[metric].mean().reset_index()
            hourly_data = hourly_data.sort_values(by="hour")
        
        hour_fig = px.line(
            hourly_data, 
            x='hour', 
            y=metric,
            markers=True,
            title=f"Hourly Pattern of {metric.replace('_', ' ').title()}",
            labels={
                'hour': 'Hour of Day', 
                metric: {
                    "ducting_likelihood": "Avg Ducting Likelihood",
                    "ul_interference": "Avg UL Interference (dBm)",
                    "cdr": "Avg Call Drop Rate"
                }[metric]
            }
        )
        
        hour_fig.update_layout(xaxis=dict(tickmode='linear', tick0=0, dtick=1))
        st.plotly_chart(hour_fig, use_container_width=True)
    
    with col2:
        # Monthly pattern - use Polars for efficient groupby if available
        if is_polars_dataframe(data) and selected_site != "All Sites":
            monthly_data_pl = site_data_pl.group_by("month").agg(pl.col(metric).mean())
            monthly_data = convert_polars_to_pandas(monthly_data_pl)
            monthly_data = monthly_data.sort_values(by="month")
        else:
            monthly_data = site_data.groupby('month')[metric].mean().reset_index()
            monthly_data = monthly_data.sort_values(by="month")
        
        month_fig = px.line(
            monthly_data, 
            x='month', 
            y=metric,
            markers=True,
            title=f"Monthly Pattern of {metric.replace('_', ' ').title()}",
            labels={
                'month': 'Month', 
                metric: {
                    "ducting_likelihood": "Avg Ducting Likelihood",
                    "ul_interference": "Avg UL Interference (dBm)",
                    "cdr": "Avg Call Drop Rate"
                }[metric]
            }
        )
        
        month_fig.update_layout(xaxis=dict(tickmode='linear', tick0=1, dtick=1))
        st.plotly_chart(month_fig, use_container_width=True)
    
    # Seasonal Decomposition
    st.subheader("Seasonal Decomposition")
    
    # Seasonal decomposition requires regular time series with no missing values
    # We'll create a daily or hourly aggregation for this purpose
    
    decomp_period = st.radio(
        "Select Decomposition Period",
        ["Daily", "Hourly"],
        horizontal=True
    )
    
    try:
        # Need pandas for statsmodels seasonal_decompose
        if decomp_period == "Daily":
            # Aggregate to daily
            if is_polars_dataframe(data) and selected_site != "All Sites":
                # Extract date from timestamp column for grouping
                ts_data_pl = site_data_pl.with_columns(
                    pl.col("timestamp").dt.date().alias("date")
                ).group_by("date").agg(pl.col(metric).mean())
                # Convert to pandas series for decomposition
                ts_data_pd = convert_polars_to_pandas(ts_data_pl)
                ts_data_pd["date"] = pd.to_datetime(ts_data_pd["date"])
                ts_data_pd = ts_data_pd.sort_values(by="date")
                ts_data = pd.Series(ts_data_pd[metric].values, index=pd.DatetimeIndex(ts_data_pd["date"]))
            else:
                ts_data = site_data.groupby(site_data['timestamp'].dt.date)[metric].mean().sort_index()
                ts_data.index = pd.DatetimeIndex(ts_data.index)
            period = 7  # Weekly seasonality
        else:
            # Aggregate to hourly
            if is_polars_dataframe(data) and selected_site != "All Sites":
                # Create datetime column combining date and hour
                # This requires pandas due to complexity of the operation
                site_data_pd = convert_polars_to_pandas(site_data_pl)
                site_data_pd["timestamp"] = pd.to_datetime(site_data_pd["timestamp"])
                site_data_pd = site_data_pd.sort_values(by="timestamp")
                ts_data = site_data_pd.groupby([site_data_pd['timestamp'].dt.date, site_data_pd['timestamp'].dt.hour])[metric].mean()
                ts_data.index.set_names(['date', 'hour'], inplace=True)
                ts_data = ts_data.reset_index()
                ts_data.columns = ['date', 'hour', metric]
                ts_data['datetime'] = ts_data.apply(lambda x: datetime.combine(x['date'], datetime.min.time()) + timedelta(hours=x['hour']), axis=1)
                ts_data = ts_data.set_index('datetime')[metric]
            else:
                ts_data = site_data.groupby([site_data['timestamp'].dt.date, site_data['timestamp'].dt.hour])[metric].mean()
                ts_data = ts_data.reset_index()
                ts_data.columns = ['date', 'hour', metric]
                ts_data['datetime'] = ts_data.apply(lambda x: datetime.combine(x['date'], datetime.min.time()) + timedelta(hours=x['hour']), axis=1)
                ts_data = ts_data.set_index('datetime')[metric]
            period = 24  # Daily seasonality
        
        # Check if we have enough data for decomposition
        if len(ts_data) >= 2 * period:
            # Perform decomposition
            decomposition = seasonal_decompose(ts_data, model='additive', period=period)
            
            # Create figures for decomposition components
            trend_fig = px.line(
                x=decomposition.trend.index, 
                y=decomposition.trend.values,
                title="Trend Component",
                labels={'x': 'Time', 'y': f"{metric.replace('_', ' ').title()} (Trend)"}
            )
            
            seasonal_fig = px.line(
                x=decomposition.seasonal.index, 
                y=decomposition.seasonal.values,
                title="Seasonal Component",
                labels={'x': 'Time', 'y': f"{metric.replace('_', ' ').title()} (Seasonal)"}
            )
            
            residual_fig = px.line(
                x=decomposition.resid.index, 
                y=decomposition.resid.values,
                title="Residual Component",
                labels={'x': 'Time', 'y': f"{metric.replace('_', ' ').title()} (Residual)"}
            )
            
            # Display the components
            # col1, col2 = st.columns(2)
            
            # with col1:
            st.plotly_chart(trend_fig, use_container_width=True)
            st.plotly_chart(residual_fig, use_container_width=True)
            
            # with col2:
            st.plotly_chart(seasonal_fig, use_container_width=True)
        else:
            st.warning(f"Not enough data points for {decomp_period.lower()} decomposition. Need at least {2 * period} points, but have {len(ts_data)}.")
    except Exception as e:
        st.error(f"Error performing seasonal decomposition: {e}")
    
    # Autocorrelation Analysis
    st.subheader("Autocorrelation Analysis")
    
    try:
        # Prepare data for autocorrelation
        if selected_site == "All Sites":
            if is_polars_dataframe(data):
                # Group by date with Polars for better performance
                acf_data_pl = data.with_columns(pl.col("timestamp").dt.date().alias("date"))
                acf_data_pl = acf_data_pl.group_by("date").agg(pl.col(metric).mean())
                # Convert to pandas for acf/pacf
                acf_data_pd = convert_polars_to_pandas(acf_data_pl)
                acf_data = acf_data_pd[metric]
            else:
                acf_data = pandas_data.groupby(pandas_data['timestamp'].dt.date)[metric].mean()
        else:
            if is_polars_dataframe(data):
                # Group by date with Polars for better performance
                acf_data_pl = site_data_pl.with_columns(pl.col("timestamp").dt.date().alias("date"))
                acf_data_pl = acf_data_pl.group_by("date").agg(pl.col(metric).mean())
                # Convert to pandas for acf/pacf
                acf_data_pd = convert_polars_to_pandas(acf_data_pl)
                acf_data = acf_data_pd[metric]
            else:
                acf_data = site_data.groupby(site_data['timestamp'].dt.date)[metric].mean()
        
        # Generate autocorrelation and partial autocorrelation plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        plot_acf(acf_data, ax=ax1, lags=30)
        ax1.set_title('Autocorrelation Function (ACF)')
        
        plot_pacf(acf_data, ax=ax2, lags=30)
        ax2.set_title('Partial Autocorrelation Function (PACF)')
        
        fig.tight_layout()
        
        # Convert matplotlib figure to plotly for better interactivity
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        
        st.markdown(f'<img src="data:image/png;base64,{img_str}" alt="Autocorrelation Plots" width="100%">', unsafe_allow_html=True)
        
        st.markdown("""
        **Interpretation:**
        - The Autocorrelation Function (ACF) shows correlations between the time series and its lagged values.
        - The Partial Autocorrelation Function (PACF) shows the correlation between the time series and its lags that is not explained by earlier lags.
        - Significant spikes at certain lags indicate potential seasonality or cyclic patterns in the data.
        """)
    except Exception as e:
        st.error(f"Error generating autocorrelation plots: {e}")
    
    # AI-powered insights
    st.subheader("AI-Powered Time Series Insights")
    
    # LLM selector for insights
    llm_model = st.radio(
        "Select LLM Model for Insights",
        ["openai", "gemini"],
        horizontal=True,
        format_func=lambda x: x.capitalize()
    )
    
    if st.button("Generate Time Series Insights"):
        with st.spinner("Analyzing time series patterns..."):
            insights = get_insights_from_llm(data, selected_site, llm_model)
            st.markdown(insights)
    
    return data
