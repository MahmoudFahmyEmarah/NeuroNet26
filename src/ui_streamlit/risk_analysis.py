import streamlit as st
import pandas as pd
import polars as pl
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from sklearn.cluster import KMeans
from datetime import datetime, timedelta
import os

from src.utils.polars_utils import convert_polars_to_pandas, convert_pandas_to_polars


def is_polars_dataframe(data):
    """Check if the dataframe is a Polars DataFrame."""
    return isinstance(data, pl.DataFrame)

def risk_analysis_tab(data):
    """
    Render the Risk Analysis tab in the Streamlit app.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset to analyze.
    """
    st.header("⚠️ Risk Analysis")
    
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
    
    if 'site_id' in pandas_data.columns:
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
            help="Select a specific site to view its risk profile"
        )
        
        # Filter data for selected site
        site_data = pandas_data[pandas_data['site_id'] == selected_site]
        
        # Convert to polars if the original data was polars
        site_data_pl = site_data
        if is_polars_dataframe(data):
            site_data_pl = convert_pandas_to_polars(site_data)
            
        st.write(f"Showing risk analysis for site: **{selected_site}**")
    else:
        st.error("Site ID column not found in the dataset.")
        return
    
    # Create a comprehensive dashboard for analyzing ducting risks
    
    # 1. Ducting likelihood by hour of day
    st.subheader(f"Ducting Likelihood Analysis for {selected_site}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Hour of day analysis
        if is_polars_dataframe(data):
            hour_risk = site_data_pl.group_by("hour").agg([
                pl.col("ducting_likelihood").mean().alias("ducting_likelihood")
            ])
            hour_risk = convert_polars_to_pandas(hour_risk)
        else:
            hour_risk = site_data.groupby('hour')['ducting_likelihood'].mean().reset_index()
        
        hour_fig = px.bar(
            hour_risk, 
            x='hour', 
            y='ducting_likelihood',
            title="Ducting Likelihood by Hour of Day",
            labels={
                'hour': 'Hour of Day', 
                'ducting_likelihood': 'Ducting Likelihood'
            }
        )
        
        hour_fig.update_layout(xaxis=dict(tickmode='linear', tick0=0, dtick=1))
        st.plotly_chart(hour_fig, use_container_width=True)
    
    with col2:
        # Month analysis
        if is_polars_dataframe(data):
            month_risk = site_data_pl.group_by("month").agg([
                pl.col("ducting_likelihood").mean().alias("ducting_likelihood")
            ])
            month_risk = convert_polars_to_pandas(month_risk)
        else:
            month_risk = site_data.groupby('month')['ducting_likelihood'].mean().reset_index()
        
        month_fig = px.bar(
            month_risk, 
            x='month', 
            y='ducting_likelihood',
            title="Ducting Likelihood by Month",
            labels={
                'month': 'Month', 
                'ducting_likelihood': 'Ducting Likelihood'
            }
        )
        
        month_fig.update_layout(xaxis=dict(tickmode='linear', tick0=1, dtick=1))
        st.plotly_chart(month_fig, use_container_width=True)
    
    # 2. Impact of Ducting on Performance Metrics
    st.subheader("Impact of Ducting on Network Performance")
    
    # Create scatter plot to show relationship between ducting and performance
    available_metrics = []
    for metric in ['ul_interference', 'cdr', 'throughput']:
        if metric in site_data.columns:
            available_metrics.append(metric)
    
    # Workaround for Plotly's serialization issue with pandas Interval objects
    # Convert any Interval objects to strings
    for col in site_data.columns:
        if pd.api.types.is_interval_dtype(site_data[col]):
            site_data[col] = site_data[col].astype(str)
    
    # Create subplot with appropriate number of columns based on available metrics
    num_metrics = len(available_metrics)
    if num_metrics == 0:
        st.warning("No performance metrics (ul_interference, cdr, throughput) available in the dataset.")
    else:
        subplot_titles = []
        for metric in available_metrics:
            if metric == 'ul_interference':
                subplot_titles.append("UL Interference vs Ducting")
            elif metric == 'cdr':
                subplot_titles.append("Call Drop Rate vs Ducting")
            elif metric == 'throughput':
                subplot_titles.append("Throughput vs Ducting")
                
        # Create subplot structure
        fig = make_subplots(rows=1, cols=num_metrics, subplot_titles=subplot_titles)

        # Define colors for ducting_likelihood = 0 and 1
        likelihood_colors = {0: 'blue', 1: 'red'}

        # Add histograms for each metric
        for i, metric in enumerate(available_metrics):
            for likelihood in [0, 1]:
                fig.add_trace(
                    go.Histogram(
                        x=site_data[metric][site_data['ducting_likelihood'] == likelihood],
                        histnorm='percent',
                        marker_color=likelihood_colors[likelihood],
                        opacity=0.5,
                        name=f'Ducting {likelihood}' if i == 0 else None,  # Add legend labels only once
                        showlegend=(i == 0)
                    ),
                    row=1, col=i+1
                )

        # Update layout
        fig.update_layout(
            title='Histograms of Metrics by Ducting Likelihood',
            barmode='overlay',
            bargap=0.1,
            bargroupgap=0.1
        )
        # # Add scatter plots for each available metric
        # for i, metric in enumerate(available_metrics):
        #     color = 'blue' if metric == 'ul_interference' else 'red' if metric == 'cdr' else 'green'
            
        #     fig.add_trace(
        #         go.Scatter(x=site_data['ducting_likelihood'], y=site_data[metric], 
        #                   mode='markers', marker=dict(color=color, opacity=0.5)),
        #         row=1, col=i+1
        #     )
        
        # Update layout
        # fig.update_layout(height=450, showlegend=False)
        # fig.update_xaxes(title_text="Ducting Likelihood")
        
        for i, metric in enumerate(available_metrics):
            if metric == 'ul_interference':
                fig.update_yaxes(title_text="UL Interference (dBm)", row=1, col=i+1)
            elif metric == 'cdr':
                fig.update_yaxes(title_text="Call Drop Rate", row=1, col=i+1)
            elif metric == 'throughput':
                fig.update_yaxes(title_text="Throughput (Mbps)", row=1, col=i+1)
        
        st.plotly_chart(fig, use_container_width=True)
    
    # 3. Risk Classification
    st.subheader("Risk Classification")
    
    # K-means clustering for risk classification
    # Select features for clustering
    if is_polars_dataframe(data):
        features_pl = site_data_pl.select([
            pl.col("ducting_likelihood"),
            pl.col("ul_interference"),
            pl.col("cdr"),
        ])
        features = convert_polars_to_pandas(features_pl)
    else:
        features = site_data[['ducting_likelihood', 'ul_interference', 'cdr']]
    
    # Scale and normalize
    features_scaled = (features - features.mean()) / features.std()
    
    # Perform K-means clustering with 3 clusters (Low, Medium, High risk)
    # Explicitly set n_init to avoid the warning
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    
    # Create a copy to avoid SettingWithCopyWarning
    site_data = site_data.copy()
    site_data.loc[:, 'risk_cluster'] = kmeans.fit_predict(features_scaled)
    
    # Determine risk levels based on cluster centroids
    # Get centroids
    centroids = pd.DataFrame(kmeans.cluster_centers_, columns=features.columns)
    # Rank clusters by ducting likelihood
    risk_ranking = centroids.sort_values('ducting_likelihood').index
    
    # Map clusters to risk levels
    risk_map = {
        risk_ranking[0]: 'Low Risk',
        risk_ranking[1]: 'Medium Risk',
        risk_ranking[2]: 'High Risk'
    }
    
    # Map clusters to colors
    color_map = {
        'Low Risk': 'green',
        'Medium Risk': 'orange',
        'High Risk': 'red'
    }
    
    # Add risk level to dataframe - using loc to avoid SettingWithCopyWarning
    site_data.loc[:, 'risk_level'] = site_data['risk_cluster'].map(lambda x: risk_map[x])
    
    # Count occurrences of each risk level
    risk_counts = site_data['risk_level'].value_counts().reset_index()
    risk_counts.columns = ['Risk Level', 'Count']
    
    # Sort by risk level
    risk_order = {'Low Risk': 0, 'Medium Risk': 1, 'High Risk': 2}
    risk_counts['Order'] = risk_counts['Risk Level'].map(risk_order)
    risk_counts = risk_counts.sort_values('Order').drop('Order', axis=1)
    
    # Create bar chart of risk levels
    risk_fig = px.bar(
        risk_counts, 
        x='Risk Level', 
        y='Count',
        title="Distribution of Risk Levels",
        color='Risk Level',
        color_discrete_map=color_map
    )
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(risk_fig, use_container_width=True)
    
    # 4. Advanced Analysis (Replacing Forecast Ducting Risk)
    st.subheader("🔎 Advanced Ducting Analysis")
    
    if is_polars_dataframe(data):
        # First ensure timestamp is in datetime format if it's a string
        if "timestamp" in site_data_pl.columns:
            # Check if timestamp column is a string type (Utf8)
            if site_data_pl.schema["timestamp"] == pl.Utf8:
                site_data_pl = site_data_pl.with_columns(
                    pl.col("timestamp").str.to_datetime()
                )
            
        analysis_data_pl = site_data_pl.with_columns(
            pl.col("timestamp").dt.date().alias("date")
        ).group_by("date").agg([
            pl.col("ducting_likelihood").mean().alias("ducting_likelihood"),
            pl.col("ul_interference").mean().alias("ul_interference"),
            pl.col("cdr").mean().alias("cdr")
        ])
        analysis_data = convert_polars_to_pandas(analysis_data_pl)
        analysis_data["date"] = pd.to_datetime(analysis_data["date"])
        analysis_data = analysis_data.sort_values(by="date")
    else:
        analysis_data = site_data.groupby(site_data['timestamp'].dt.date).agg({
            'ducting_likelihood': 'mean',
            'ul_interference': 'mean',
            'cdr': 'mean'
        }).reset_index()
    
    analysis_tabs = st.tabs(["Anomaly Detection", "Correlation Insights", "Trend Analysis"])
    
    # Anomaly Detection tab
    with analysis_tabs[0]:
        st.write("Detecting anomalies in ducting patterns at this site")
        
        # Choose method for anomaly detection
        method = st.radio(
            "Select anomaly detection method:",
            ["Standard Deviation", "Interquartile Range (IQR)", "Z-Score"],
            horizontal=True
        )
        
        # Choose metric for anomaly detection
        anomaly_metric = st.selectbox(
            "Select metric for anomaly detection:",
            ["ducting_likelihood", "ul_interference", "cdr"],
            index=0
        )
        
        try:
            if method == "Standard Deviation":
                # Standard deviation method
                mean = analysis_data[anomaly_metric].mean()
                std = analysis_data[anomaly_metric].std()
                threshold = st.slider("Standard Deviation Threshold", 1.0, 3.0, 2.0, 0.1)
                
                analysis_data['lower_bound'] = mean - threshold * std
                analysis_data['upper_bound'] = mean + threshold * std
                analysis_data['is_anomaly'] = (analysis_data[anomaly_metric] < analysis_data['lower_bound']) | (analysis_data[anomaly_metric] > analysis_data['upper_bound'])
                
            elif method == "Interquartile Range (IQR)":
                # IQR method
                Q1 = analysis_data[anomaly_metric].quantile(0.25)
                Q3 = analysis_data[anomaly_metric].quantile(0.75)
                IQR = Q3 - Q1
                threshold = st.slider("IQR Multiplier", 1.0, 3.0, 1.5, 0.1)
                
                analysis_data['lower_bound'] = Q1 - threshold * IQR
                analysis_data['upper_bound'] = Q3 + threshold * IQR
                analysis_data['is_anomaly'] = (analysis_data[anomaly_metric] < analysis_data['lower_bound']) | (analysis_data[anomaly_metric] > analysis_data['upper_bound'])
                
            else:  # Z-Score method
                # Z-Score method
                from scipy import stats
                threshold = st.slider("Z-Score Threshold", 1.0, 4.0, 3.0, 0.1)
                
                analysis_data['z_score'] = stats.zscore(analysis_data[anomaly_metric])
                analysis_data['is_anomaly'] = abs(analysis_data['z_score']) > threshold
                analysis_data['lower_bound'] = analysis_data[anomaly_metric].mean() - threshold * analysis_data[anomaly_metric].std()
                analysis_data['upper_bound'] = analysis_data[anomaly_metric].mean() + threshold * analysis_data[anomaly_metric].std()
            
            # Plot the anomalies
            fig = go.Figure()
            
            # Plot the metric values
            fig.add_trace(go.Scatter(
                x=analysis_data['date'],
                y=analysis_data[anomaly_metric],
                mode='lines+markers',
                name=anomaly_metric.replace('_', ' ').title(),
                line=dict(color='royalblue')
            ))
            
            # Add upper and lower bounds
            fig.add_trace(go.Scatter(
                x=analysis_data['date'],
                y=analysis_data['upper_bound'],
                mode='lines',
                name='Upper Bound',
                line=dict(dash='dash', color='red', width=1)
            ))
            
            fig.add_trace(go.Scatter(
                x=analysis_data['date'],
                y=analysis_data['lower_bound'],
                mode='lines',
                name='Lower Bound',
                line=dict(dash='dash', color='red', width=1)
            ))
            
            # Highlight anomalies
            anomalies = analysis_data[analysis_data['is_anomaly']]
            if not anomalies.empty:
                fig.add_trace(go.Scatter(
                    x=anomalies['date'],
                    y=anomalies[anomaly_metric],
                    mode='markers',
                    name='Anomaly',
                    marker=dict(color='red', size=10, symbol='x')
                ))
            
            fig.update_layout(
                title=f"Anomaly Detection: {anomaly_metric.replace('_', ' ').title()} for {selected_site}",
                xaxis_title="Date",
                yaxis_title=anomaly_metric.replace('_', ' ').title(),
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show anomaly statistics
            total_anomalies = anomalies.shape[0]
            anomaly_percentage = (total_anomalies / analysis_data.shape[0]) * 100
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Anomalies", f"{total_anomalies}")
            with col2:
                st.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")
            with col3:
                st.metric("Normal Observations", f"{analysis_data.shape[0] - total_anomalies}")
                
            # Show detailed anomaly information
            if not anomalies.empty:
                st.subheader("Anomaly Details")
                st.dataframe(anomalies[['date', anomaly_metric, 'is_anomaly']], use_container_width=True)
            else:
                st.success("No anomalies detected with the current settings.")
                
        except Exception as e:
            st.error(f"Error performing anomaly detection: {str(e)}")
    
    # Correlation Insights tab
    with analysis_tabs[1]:
        st.write("Analyzing correlations between ducting and network performance")
        
        try:
            # Calculate correlations
            correlation_data = analysis_data[['ducting_likelihood', 'ul_interference', 'cdr']]
            correlation_matrix = correlation_data.corr()
            
            # Create heatmap
            fig = px.imshow(
                correlation_matrix,
                text_auto=".3f",
                title=f"Correlation Matrix for {selected_site}",
                color_continuous_scale="RdBu_r",
                labels=dict(x="Metric", y="Metric", color="Correlation"),
                x=correlation_matrix.columns,
                y=correlation_matrix.columns
            )
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            # Display interpretation
            st.subheader("Interpretation")
            
            ducting_ul_corr = correlation_matrix.loc['ducting_likelihood', 'ul_interference']
            ducting_cdr_corr = correlation_matrix.loc['ducting_likelihood', 'cdr']
            
            if abs(ducting_ul_corr) > 0.5:
                corr_strength = "strong"
            elif abs(ducting_ul_corr) > 0.3:
                corr_strength = "moderate"
            else:
                corr_strength = "weak"
                
            corr_direction = "positive" if ducting_ul_corr > 0 else "negative"
            
            st.write(f"- Ducting has a **{corr_strength} {corr_direction} correlation** ({ducting_ul_corr:.3f}) with uplink interference at this site.")
            
            if abs(ducting_cdr_corr) > 0.5:
                corr_strength = "strong"
            elif abs(ducting_cdr_corr) > 0.3:
                corr_strength = "moderate"
            else:
                corr_strength = "weak"
                
            corr_direction = "positive" if ducting_cdr_corr > 0 else "negative"
            
            st.write(f"- Ducting has a **{corr_strength} {corr_direction} correlation** ({ducting_cdr_corr:.3f}) with call drop rate at this site.")
            
            # Recommendations based on correlations
            st.subheader("Recommendations")
            
            if abs(ducting_ul_corr) > 0.3 or abs(ducting_cdr_corr) > 0.3:
                st.write("Based on the correlations observed:")
                
                if ducting_ul_corr > 0.3:
                    st.write("- Monitor UL interference levels closely during predicted ducting events")
                    st.write("- Consider adjusting the antenna tilt during high-risk ducting periods")
                
                if ducting_cdr_corr > 0.3:
                    st.write("- Schedule preventive maintenance before high-risk ducting seasons")
                    st.write("- Implement adaptive power control algorithms to mitigate ducting effects")
            else:
                st.write("This site shows limited correlation between ducting and performance metrics. Standard monitoring procedures should be sufficient.")
                
        except Exception as e:
            st.error(f"Error analyzing correlations: {str(e)}")
    
    # Trend Analysis tab
    with analysis_tabs[2]:
        st.write("Analyzing long-term trends in ducting occurrence")
        
        try:
            # Resample data to different time periods
            time_period = st.radio(
                "Select time period for trend analysis:",
                ["Daily", "Weekly", "Monthly"],
                horizontal=True
            )
            
            trend_metric = st.selectbox(
                "Select metric for trend analysis:",
                ["ducting_likelihood", "ul_interference", "cdr"],
                index=0
            )
            
            # Convert date to datetime for resampling
            analysis_data['datetime'] = pd.to_datetime(analysis_data['date'])
            analysis_data.set_index('datetime', inplace=True)
            
            if time_period == "Daily":
                # Daily data is already available
                trend_data = analysis_data.copy()
                trend_period = "Daily"
            elif time_period == "Weekly":
                trend_data = analysis_data.resample('W').mean().reset_index()
                trend_period = "Weekly"
            else:  # Monthly
                trend_data = analysis_data.resample('M').mean().reset_index()
                trend_period = "Monthly"
                
            # Reset index for plotting
            if time_period != "Daily":
                trend_data = trend_data.reset_index(drop=True)
            else:
                trend_data = trend_data.reset_index()
            
            # Add trend line using moving average
            window_size = st.slider(f"Moving Average Window Size ({trend_period} periods)", 2, 10, 3)
            
            trend_data[f'{trend_metric}_MA'] = trend_data[trend_metric].rolling(window=window_size).mean()
            
            # Create trend plot
            fig = go.Figure()
            
            # Add the raw data
            fig.add_trace(go.Scatter(
                x=trend_data['datetime'] if 'datetime' in trend_data.columns else range(len(trend_data)),
                y=trend_data[trend_metric],
                mode='markers',
                name=trend_metric.replace('_', ' ').title(),
                marker=dict(color='royalblue', size=6)
            ))
            
            # Add the moving average trend line
            fig.add_trace(go.Scatter(
                x=trend_data['datetime'] if 'datetime' in trend_data.columns else range(len(trend_data)),
                y=trend_data[f'{trend_metric}_MA'],
                mode='lines',
                name=f'{window_size}-period Moving Average',
                line=dict(color='red', width=2)
            ))
            
            fig.update_layout(
                title=f"{trend_period} Trend Analysis: {trend_metric.replace('_', ' ').title()} for {selected_site}",
                xaxis_title="Date" if 'datetime' in trend_data.columns else "Period",
                yaxis_title=trend_metric.replace('_', ' ').title(),
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Trend interpretation
            if len(trend_data) > window_size:
                # Calculate slope of the trend using the last few points of the moving average
                last_points = trend_data[f'{trend_metric}_MA'].dropna().tail(5)
                
                if len(last_points) >= 2:
                    slope = (last_points.iloc[-1] - last_points.iloc[0]) / (len(last_points) - 1)
                    
                    st.subheader("Trend Interpretation")
                    
                    if slope > 0.01:
                        st.warning(f"The {trend_metric.replace('_', ' ')} shows an **increasing trend** over the analyzed period.")
                        st.write(f"Consider implementing additional monitoring and mitigation measures to address the rising {trend_metric.replace('_', ' ')}.")
                    elif slope < -0.01:
                        st.success(f"The {trend_metric.replace('_', ' ')} shows a **decreasing trend** over the analyzed period.")
                        st.write(f"Current measures appear effective at reducing {trend_metric.replace('_', ' ')}. Continue monitoring to ensure the trend continues.")
                    else:
                        st.info(f"The {trend_metric.replace('_', ' ')} shows a **stable trend** over the analyzed period.")
                        st.write(f"Maintain current monitoring and mitigation practices.")
                    
                    # Display seasonal patterns if monthly view
                    if time_period == "Monthly" and len(trend_data) >= 12:
                        # Group by month to check for seasonality
                        trend_data['month'] = trend_data['datetime'].dt.month
                        monthly_avg = trend_data.groupby('month')[trend_metric].mean()
                        
                        max_month = monthly_avg.idxmax()
                        min_month = monthly_avg.idxmin()
                        
                        month_names = ['January', 'February', 'March', 'April', 'May', 'June', 
                                      'July', 'August', 'September', 'October', 'November', 'December']
                        
                        st.subheader("Seasonal Patterns")
                        st.write(f"- Highest average {trend_metric.replace('_', ' ')}: **{month_names[max_month-1]}**")
                        st.write(f"- Lowest average {trend_metric.replace('_', ' ')}: **{month_names[min_month-1]}**")
                        
                        # Recommendations based on seasonality
                        st.write("**Seasonal Recommendations:**")
                        st.write(f"- Schedule intensive monitoring during {month_names[max_month-1]}")
                        st.write(f"- Consider maintenance and upgrades during {month_names[min_month-1]}")
            
        except Exception as e:
            st.error(f"Error performing trend analysis: {str(e)}")

    
    return data
