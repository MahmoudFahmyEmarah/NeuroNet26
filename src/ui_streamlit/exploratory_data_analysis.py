import streamlit as st
import pandas as pd
import polars as pl
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils.polars_utils import convert_polars_to_pandas, is_polars_dataframe

def exploratory_data_analysis_tab(data=None):
    """
    Render the Exploratory Data Analysis tab in the Streamlit app.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset to analyze.
    """
    st.header("🔍 Exploratory Data Analysis")
    
    if data is None:
        st.error("No data available for analysis. Please load data first.")
        return
    
    # Convert to pandas for visualization if needed
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    else:
        pandas_data = data
        
    # Double-check that we have a pandas DataFrame
    if not isinstance(pandas_data, pd.DataFrame):
        st.error(f"Data conversion failed. Expected pandas DataFrame, got {type(pandas_data)}")
        return
    
    # Add site selection
    if 'site_id' in pandas_data.columns:
        # Get list of unique site IDs
        site_ids = ["All Sites"] + sorted(pandas_data['site_id'].unique().tolist())
        
        # Create site selection widget
        selected_site = st.selectbox("Select Site for Analysis:", site_ids)
        
        # Filter data based on selected site
        try:
            if selected_site != "All Sites":
                filtered_data = pandas_data.loc[pandas_data['site_id'] == selected_site].copy()
                if len(filtered_data) == 0:
                    st.warning(f"No data found for site {selected_site}. Showing all sites instead.")
                    filtered_data = pandas_data.copy()
                else:
                    st.write(f"Showing analysis for site: **{selected_site}**")
            else:
                filtered_data = pandas_data.copy()
                st.write("Showing analysis for **all sites**")
        except Exception as e:
            st.error(f"Error during data filtering: {str(e)}")
            filtered_data = pandas_data.copy()
    else:
        filtered_data = pandas_data
        st.warning("No site_id column found in the dataset. Showing analysis for all data.")
    
    # Create tabs for different analysis sections
    eda_tabs = st.tabs([
        "📊 Distribution Analysis", 
        "🔄 Correlation Analysis", 
        "📅 Temporal Patterns",
        "📍 Spatial Analysis"
    ])
    
    # Distribution Analysis tab
    with eda_tabs[0]:
        st.subheader("Variable Distributions")
        
        # Select variable for distribution analysis
        numeric_cols = filtered_data.select_dtypes(include=['number']).columns.tolist()
        selected_var = st.selectbox("Select variable for distribution analysis:", numeric_cols)
        
        # Create distribution plot
        fig_dist = make_subplots(rows=1, cols=2, 
                           subplot_titles=["Histogram", "Box Plot"],
                           specs=[[{"type": "xy"}, {"type": "xy"}]])
        
        # Add histogram (handle case where column might not exist)
        try:
            # Make sure the selected variable exists in the dataframe
            if selected_var in filtered_data.columns:
                # Safely extract the column data - avoid KeyError
                data_values = filtered_data[selected_var].dropna().values
                
                fig_dist.add_trace(
                    go.Histogram(
                        x=data_values,
                        name="Distribution",
                        marker=dict(color="#4C9AFF"),
                        opacity=0.7
                    ),
                    row=1, col=1
                )
                
                # Add boxplot
                fig_dist.add_trace(
                    go.Box(
                        y=data_values,
                        name="Box Plot",
                        marker=dict(color="#4C9AFF")
                    ),
                    row=1, col=2
                )
            else:
                st.error(f"Column '{selected_var}' not found in the dataframe. Available columns: {filtered_data.columns.tolist()}")
        except Exception as e:
            st.error(f"Error generating histogram: {str(e)}")
            st.write(f"DataFrame info: {filtered_data.info()}")
            st.write(f"Selected variable: {selected_var}")
        
        fig_dist.update_layout(
            height=500,
            title=f"Distribution of {selected_var}" + (f" for {selected_site}" if selected_site != "All Sites" else ""),
            showlegend=False
        )
        
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Distribution statistics
        st.subheader(f"Statistics for {selected_var}")
        
        # Only display statistics if the column exists and we successfully created the histogram
        try:
            if selected_var in filtered_data.columns:
                # Get the data values as a pandas Series to avoid KeyError
                var_data = filtered_data[selected_var].dropna()
                
                if len(var_data) > 0:
                    stats_cols = st.columns(3)
                    with stats_cols[0]:
                        st.metric("Mean", f"{var_data.mean():.4f}")
                        st.metric("Skewness", f"{var_data.skew():.4f}" if len(var_data) > 2 else "N/A")
                    with stats_cols[1]:
                        st.metric("Median", f"{var_data.median():.4f}")
                        st.metric("Kurtosis", f"{var_data.kurtosis():.4f}" if len(var_data) > 3 else "N/A")
                    with stats_cols[2]:
                        st.metric("Std Dev", f"{var_data.std():.4f}" if len(var_data) > 1 else "N/A")
                        st.metric("Range", f"{var_data.max() - var_data.min():.4f}" if len(var_data) > 1 else "N/A")
                else:
                    st.warning(f"No non-null data available for {selected_var}")
            else:
                st.error(f"Cannot calculate statistics: Column '{selected_var}' not found in the dataframe")
        except Exception as e:
            st.error(f"Error calculating statistics: {str(e)}")
            # Provide debug information in case of error
            if 'filtered_data' in locals() and isinstance(filtered_data, pd.DataFrame):
                st.write(f"Dataframe columns: {filtered_data.columns.tolist()}")
                st.write(f"Dataframe shape: {filtered_data.shape}")
            else:
                st.write("filtered_data is not a valid pandas DataFrame")
        
        # Distribution by category
        st.subheader("Distribution by Category")
        
        cat_cols = ["site_id", "frequency", "season", "hour"]
        cat_cols = [col for col in cat_cols if col in filtered_data.columns]
        
        # Remove site_id from category columns if a specific site is selected
        if selected_site != "All Sites" and "site_id" in cat_cols:
            cat_cols.remove("site_id")
        
        if cat_cols:
            category = st.selectbox("Select category:", cat_cols)
            
            fig_cat = px.box(
                filtered_data,
                x=category,
                y=selected_var,
                color=category,
                title=f"{selected_var} by {category}" + (f" for {selected_site}" if selected_site != "All Sites" else "")
            )
            
            fig_cat.update_layout(height=500)
            st.plotly_chart(fig_cat, use_container_width=True)
    
    # Correlation Analysis tab
    with eda_tabs[1]:
        st.subheader("Variable Correlations")
        
        # Select variables for correlation
        numeric_cols = filtered_data.select_dtypes(include=['number']).columns.tolist()
        
        correlation_type = st.radio(
            "Select correlation type:",
            ["Pearson", "Spearman"],
            horizontal=True
        )
        
        corr_method = correlation_type.lower()
        
        if corr_method == "pearson":
            corr_title = "Pearson Correlation (Linear Relationship)"
        else:
            corr_title = "Spearman Correlation (Monotonic Relationship)"
        
        # Calculate correlation matrix
        corr_matrix = filtered_data[numeric_cols].corr(method=corr_method)
        
        # Create heatmap
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title=corr_title + (f" for {selected_site}" if selected_site != "All Sites" else "")
        )
        
        fig_corr.update_layout(height=600)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Scatter plot for relationship exploration
        st.subheader("Explore Relationships")
        
        col1, col2 = st.columns(2)
        with col1:
            x_var = st.selectbox("Select X variable:", numeric_cols, index=0)
        with col2:
            y_var = st.selectbox("Select Y variable:", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
        
        color_var = st.selectbox("Color by:", ["None"] + filtered_data.columns.tolist())
        
        if color_var == "None":
            fig_scatter = px.scatter(
                filtered_data,
                x=x_var,
                y=y_var,
                title=f"Relationship between {x_var} and {y_var}" + (f" for {selected_site}" if selected_site != "All Sites" else ""),
                trendline="ols"
            )
        else:
            fig_scatter = px.scatter(
                filtered_data,
                x=x_var,
                y=y_var,
                color=color_var,
                title=f"Relationship between {x_var} and {y_var} (Colored by {color_var})" + (f" for {selected_site}" if selected_site != "All Sites" else ""),
                trendline="ols"
            )
            
        fig_scatter.update_layout(height=500)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Temporal Patterns tab
    with eda_tabs[2]:
        st.subheader("Temporal Patterns Analysis")
        
        # Add hour and date columns if needed
        temporal_df = filtered_data.copy()
        if 'timestamp' in temporal_df.columns:
            # Check if timestamp is a string and convert to datetime if needed
            if pd.api.types.is_string_dtype(temporal_df['timestamp']):
                temporal_df['timestamp'] = pd.to_datetime(temporal_df['timestamp'])
                
            if 'hour' not in temporal_df.columns:
                temporal_df['hour'] = temporal_df['timestamp'].dt.hour
            if 'date' not in temporal_df.columns:
                temporal_df['date'] = temporal_df['timestamp'].dt.date
            if 'month' not in temporal_df.columns:
                temporal_df['month'] = temporal_df['timestamp'].dt.month
        
        # Time-based variable selection
        time_vars = ["ducting_likelihood", "ul_interference", "cdr"]
        time_vars = [var for var in time_vars if var in temporal_df.columns]
        
        if time_vars:
            selected_time_var = st.selectbox("Select variable for temporal analysis:", time_vars)
            
            # Hourly patterns
            st.subheader("Hourly Patterns")
            
            hourly_data = temporal_df.groupby('hour')[selected_time_var].mean().reset_index()
            
            fig_hourly = px.line(
                hourly_data,
                x='hour',
                y=selected_time_var,
                markers=True,
                title=f"Average {selected_time_var} by Hour of Day" + (f" for {selected_site}" if selected_site != "All Sites" else "")
            )
            
            fig_hourly.update_layout(
                xaxis_title="Hour of Day",
                yaxis_title=f"Average {selected_time_var}"
            )
            
            st.plotly_chart(fig_hourly, use_container_width=True)
            
            # Monthly patterns if data spans multiple months
            if 'month' in temporal_df.columns and temporal_df['month'].nunique() > 1:
                st.subheader("Monthly Patterns")
                
                monthly_data = temporal_df.groupby('month')[selected_time_var].mean().reset_index()
                
                fig_monthly = px.line(
                    monthly_data,
                    x='month',
                    y=selected_time_var,
                    markers=True,
                    title=f"Average {selected_time_var} by Month" + (f" for {selected_site}" if selected_site != "All Sites" else "")
                )
                
                fig_monthly.update_layout(
                    xaxis_title="Month",
                    yaxis_title=f"Average {selected_time_var}",
                    xaxis=dict(
                        tickmode='array',
                        tickvals=list(range(1, 13)),
                        ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                    )
                )
                
                st.plotly_chart(fig_monthly, use_container_width=True)
            
            # Heatmap: Hour vs. Day
            if 'date' in temporal_df.columns and temporal_df['date'].nunique() > 1:
                st.subheader("Daily-Hourly Heatmap")
                
                # Pivot data for heatmap
                heatmap_data = temporal_df.pivot_table(
                    index='hour',
                    columns='date',
                    values=selected_time_var,
                    aggfunc='mean'
                )
                
                fig_heatmap = px.imshow(
                    heatmap_data,
                    title=f"{selected_time_var} by Hour and Day" + (f" for {selected_site}" if selected_site != "All Sites" else ""),
                    color_continuous_scale="Viridis"
                )
                
                fig_heatmap.update_layout(
                    height=500,
                    xaxis_title="Date",
                    yaxis_title="Hour of Day"
                )
                
                st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Spatial Analysis tab
    with eda_tabs[3]:
        st.subheader("Spatial Analysis")
        
        if all(col in pandas_data.columns for col in ['latitude', 'longitude']):
            # For spatial analysis, we always want to show all sites (or most sites)
            # even if a specific site is selected for other analyses
            spatial_data = pandas_data
            if selected_site != "All Sites":
                # If a specific site is selected, highlight it in the map
                highlight_site = selected_site
                st.info(f"Showing all sites in the map. Selected site ({selected_site}) will be highlighted.")
            else:
                highlight_site = None
            
            # Select variable for spatial analysis
            spatial_vars = ["ducting_likelihood", "ul_interference", "cdr"]
            spatial_vars = [var for var in spatial_vars if var in spatial_data.columns]
            
            if spatial_vars:
                selected_spatial_var = st.selectbox("Select variable for spatial analysis:", spatial_vars)
                
                # Get site-level aggregation
                site_data = spatial_data.groupby(['site_id', 'latitude', 'longitude'])[selected_spatial_var].mean().reset_index()
                
                # If a specific site is selected, modify the marker size and color
                if highlight_site:
                    # Create a column to indicate if this is the highlighted site
                    site_data['is_highlighted'] = site_data['site_id'] == highlight_site
                    site_data['marker_size'] = site_data['is_highlighted'].apply(lambda x: 15 if x else 8)
                    
                    # Create scatter mapbox with highlighted site
                    fig_map = px.scatter_mapbox(
                        site_data,
                        lat="latitude",
                        lon="longitude",
                        color=selected_spatial_var,
                        size="marker_size",
                        hover_name="site_id",
                        color_continuous_scale="Viridis",
                        size_max=15,
                        zoom=10,
                        title=f"Spatial Distribution of {selected_spatial_var} (Highlighted: {highlight_site})"
                    )
                else:
                    # Create scatter mapbox without highlighting
                    fig_map = px.scatter_mapbox(
                        site_data,
                        lat="latitude",
                        lon="longitude",
                        color=selected_spatial_var,
                        size=site_data[selected_spatial_var].abs(),
                        hover_name="site_id",
                        color_continuous_scale=px.colors.diverging.RdBu,  # Diverging color scale
                        color_continuous_midpoint=0,  # Center the diverging scale around 0
                        size_max=15,
                        zoom=10,
                        title=f"Spatial Distribution of {selected_spatial_var}"
                    )
                
                fig_map.update_layout(
                    mapbox_style="open-street-map",
                    height=600,
                    margin={"r": 0, "t": 50, "l": 0, "b": 0}
                )
                
                st.plotly_chart(fig_map, use_container_width=True)
                
                # Clustering by location
                st.subheader("Site Clustering Analysis")
                
                cluster_vars = st.multiselect(
                    "Select variables for clustering:",
                    spatial_vars,
                    default=[selected_spatial_var] if selected_spatial_var else []
                )
                
                if cluster_vars and len(cluster_vars) > 0:
                    # Create a dataset for clustering viz
                    cluster_data = pandas_data.groupby('site_id')[cluster_vars + ['latitude', 'longitude']].mean().reset_index()
                    
                    # Highlight selected site in clustering view if applicable
                    if highlight_site:
                        highlighted_data = cluster_data[cluster_data['site_id'] == highlight_site]
                        other_data = cluster_data[cluster_data['site_id'] != highlight_site]
                        
                        fig_cluster = px.scatter(
                            other_data,
                            x="longitude",
                            y="latitude",
                            color=cluster_vars[0] if len(cluster_vars) > 0 else None,
                            size=cluster_data[cluster_vars[1]].abs() if len(cluster_vars) > 1 else None,
                            hover_name="site_id",
                            title=f"Site Clustering by Performance Metrics (Highlighted: {highlight_site})"
                        )
                        
                        # Add highlighted site with a different marker
                        if not highlighted_data.empty:
                            fig_cluster.add_trace(
                                go.Scatter(
                                    x=highlighted_data["longitude"],
                                    y=highlighted_data["latitude"],
                                    mode="markers",
                                    marker=dict(size=15, color="red", line=dict(width=2, color="black")),
                                    name=f"Selected Site: {highlight_site}",
                                    hoverinfo="text",
                                    text=highlighted_data["site_id"]
                                )
                            )
                    else:
                        fig_cluster = px.scatter(
                            cluster_data,
                            x="longitude",
                            y="latitude",
                            color=cluster_vars[0] if len(cluster_vars) > 0 else None,
                            size=cluster_data[cluster_vars[1]].abs() if len(cluster_vars) > 1 else None,
                            hover_name="site_id",
                            title="Site Clustering by Performance Metrics"
                        )
                    
                    fig_cluster.update_layout(height=500)
                    st.plotly_chart(fig_cluster, use_container_width=True)
            else:
                st.warning("No appropriate variables available for spatial analysis.")
        else:
            st.warning("Latitude and longitude data not available for spatial analysis.")
