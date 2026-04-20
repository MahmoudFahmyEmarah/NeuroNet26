import streamlit as st
import pandas as pd
import polars as pl
import numpy as np
import json
import os

from src.utils.data_utils import load_data, get_column_descriptions
from src.utils.polars_utils import convert_polars_to_pandas, convert_pandas_to_polars
from src.ui_utils.generate_descriptions import generate_column_descriptions

def is_polars_dataframe(data):
    """Check if the dataframe is a Polars DataFrame."""
    return isinstance(data, pl.DataFrame)

def data_overview_tab(data=None, uploaded_file=None):
    """
    Render the Data Overview tab in the Streamlit app.
    
    Args:
        data (pd.DataFrame or pl.DataFrame, optional): The dataset. If None, loads from default path.
        uploaded_file: The uploaded file object if a custom file is provided.
    """
    st.header("📊 Data Overview")
    
    # Load data if not provided
    if data is None:
        if uploaded_file is not None:
            try:
                # Try to use Polars first for better performance
                try:
                    data = pl.read_csv(uploaded_file)
                    data = data.with_columns(pl.col("timestamp").str.to_datetime())
                    try:
                        data = data.with_columns([pl.col("is_coastal").cast(pl.Int8)])
                    except Exception as e:
                        st.error(f"is_coastal is not included in data columns: {e}")
                    st.success("Custom dataset loaded successfully with Polars!")
                except Exception:
                    # Fall back to pandas if there's an issue with Polars
                    data = pd.read_csv(uploaded_file)
                    data['timestamp'] = pd.to_datetime(data['timestamp'])
                    try:
                        data["is_coastal"] = data["is_coastal"].astype(int)
                    except Exception as e:
                        st.error(f"is_coastal is not included in data columns: {e}")
                    st.success("Custom dataset loaded successfully with Pandas!")
            except Exception as e:
                st.error(f"Error loading uploaded file: {e}")
                return None
        else:
            data = load_data()
            if data is None:
                st.error("Error loading default dataset. Please check the file path.")
                return None
    
    # Convert to pandas for Streamlit visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Display basic dataset information
    st.subheader("Dataset Information")
    
    # Get metrics using the appropriate method for Polars or Pandas
    if is_polars_dataframe(data):
        total_records = data.shape[0]
        unique_sites = data.select(pl.col("site_id").n_unique()).item()
        date_range = f"{data.select(pl.col('timestamp').min()).item().date()} to {data.select(pl.col('timestamp').max()).item().date()}"
        total_ducting = data.select(pl.col("ducting_likelihood").sum()).item()
    else:
        total_records = len(data)
        unique_sites = data['site_id'].nunique()
        date_range = f"[{data['timestamp'].min().date()}] to [{data['timestamp'].max().date()}]"
        total_ducting = data['ducting_likelihood'].sum()
    
    ducting_percentage = (total_ducting / total_records) * 100
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Records", f"{total_records:,}")
        st.metric("Unique Sites", f"{unique_sites:,}")
    
    with col2:
        st.metric("Date Range", date_range)
        st.metric("Total Ducting Events", f"{int(total_ducting):,} ({ducting_percentage:.3f}%)")
    
    # Display sample data using pandas for compatibility with Streamlit
    st.subheader("Sample Data")
    st.dataframe(pandas_data.head(10), use_container_width=True)
    
    # Display column descriptions with scientific explanation
    st.subheader("Column Descriptions")
    
    # Generate descriptions if they don't exist
    try:
        descriptions = get_column_descriptions()
        if not descriptions:
            if st.button("Generate Column Descriptions"):
                with st.spinner("Generating column descriptions using AI..."):
                    descriptions = generate_column_descriptions()
                st.success("Column descriptions generated successfully!")
    except Exception as e:
        st.error(f"Error getting column descriptions: {e}")
        descriptions = {}
    
    # Display descriptions in an expandable format
    for col in pandas_data.columns:
        if col in descriptions:
            with st.expander(f"**{col}**"):
                st.write(descriptions[col])
                
                # Show basic statistics for numeric columns
                if pd.api.types.is_numeric_dtype(pandas_data[col]) and col not in ["sector", "month", "hour"]:
                    stats_col1, stats_col2, stats_col3 = st.columns(3)
                    
                    # Calculate statistics using the appropriate method
                    if is_polars_dataframe(data):
                        mean_val = data.select(pl.col(col).mean()).item()
                        median_val = data.select(pl.col(col).median()).item()
                        std_val = data.select(pl.col(col).std()).item()
                    else:
                        mean_val = pandas_data[col].mean()
                        median_val = pandas_data[col].median()
                        std_val = pandas_data[col].std()
                    
                    with stats_col1:
                        st.metric("Mean", f"{mean_val:.4f}")
                    with stats_col2:
                        st.metric("Median", f"{median_val:.4f}")
                    with stats_col3:
                        st.metric("Std Dev", f"{std_val:.4f}")
    
    # Display summary statistics
    st.subheader("Summary Statistics")
    
    # Calculate summary statistics
    numeric_cols = pandas_data.select_dtypes(include="number").columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ["sector", "month", "hour", "day_of_week"]]

    summary_pandas = pandas_data[numeric_cols].describe()

    # if is_polars_dataframe(data):
    #     # Use Polars for numeric columns only
    #     numeric_cols = [col for col in data.columns if data[col].dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64]]
    #     summary_df = data.select([
    #         pl.col(col).mean().alias(f"{col}_mean") for col in numeric_cols
    #     ] + [
    #         pl.col(col).median().alias(f"{col}_median") for col in numeric_cols
    #     ] + [
    #         pl.col(col).std().alias(f"{col}_std") for col in numeric_cols
    #     ] + [
    #         pl.col(col).min().alias(f"{col}_min") for col in numeric_cols
    #     ] + [
    #         pl.col(col).max().alias(f"{col}_max") for col in numeric_cols
    #     ] + [
    #         pl.col(col).count().alias(f"{col}_count") for col in numeric_cols
    #     ])
        
    #     # Convert to pandas for display
    #     summary_pandas = pandas_data[numeric_cols].describe()
    # else:
    #     summary_pandas = pandas_data.describe()
    
    st.dataframe(summary_pandas, use_container_width=True)
    
    # Ducting analysis summary
    st.subheader("Ducting Effect Analysis Per Site")

    unique_sites = pandas_data['site_id'].dropna().unique()
    selected_site = st.selectbox("Select a site:", sorted(unique_sites))
    
    # Calculate ducting summary using appropriate method
    if is_polars_dataframe(data):
        data = data.filter(pl.col("site_id") == selected_site)
        total_obs = data.shape[0]
        ducting_obs = data.filter(pl.col("ducting_likelihood") > 0).shape[0]
        ducting_pct = 100 * data.select(pl.col("ducting_likelihood").mean()).item()
        avg_interference = data.select(pl.col("ul_interference").mean()).item()
        avg_interference_ducting = data.filter(pl.col("ducting_likelihood") > 0).select(pl.col("ul_interference").mean()).item()
        avg_cdr = data.select(pl.col("cdr").mean()).item()
        avg_cdr_ducting = data.filter(pl.col("ducting_likelihood") > 0).select(pl.col("cdr").mean()).item()
    else:
        data = data[data["site_id"] == selected_site]
        total_obs = len(data)
        ducting_obs = data[data['ducting_likelihood'] > 0].shape[0]
        ducting_pct = 100 * data['ducting_likelihood'].mean()
        avg_interference = data['ul_interference'].mean()
        avg_interference_ducting = data[data['ducting_likelihood'] > 0]['ul_interference'].mean()
        avg_cdr = data['cdr'].mean()
        avg_cdr_ducting = data[data['ducting_likelihood'] > 0]['cdr'].mean()
    
    ducting_summary = {
        "Total Observations": total_obs,
        "Observations with Ducting": ducting_obs,
        "Percentage with Ducting": f"{ducting_pct:.2f}%",
        "Average UL Interference Overall": f"{avg_interference:.2f} dBm",
        "Average UL Interference during Ducting": f"{avg_interference_ducting:.2f} dBm",
        "Average CDR Overall": f"{avg_cdr:.4f}",
        "Average CDR during Ducting": f"{avg_cdr_ducting:.4f}"
    }
    
    # Display ducting summary in a better format
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Observations with Ducting", f"{ducting_summary['Observations with Ducting']:,} ({ducting_summary['Percentage with Ducting']})")
        st.metric("Avg UL Interference Overall", ducting_summary['Average UL Interference Overall'])
        st.metric("Avg CDR Overall", ducting_summary['Average CDR Overall'])
    
    with col2:
        st.metric("Total Observations", f"{ducting_summary['Total Observations']:,}")
        st.metric("Avg UL Interference during Ducting", ducting_summary['Average UL Interference during Ducting'])
        st.metric("Avg CDR during Ducting", ducting_summary['Average CDR during Ducting'])
    
    # Return the data in the original format
    return data
