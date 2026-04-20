import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import polars as pl
import numpy as np
from datetime import datetime, timedelta
import streamlit as st
import io
import base64
from src.utils.polars_utils import convert_polars_to_pandas, is_polars_dataframe

# Set seaborn style
sns.set(style="whitegrid")

def plot_ducting_correlation(data):
    """
    Create correlation plots focused on ducting likelihood and its relation to other variables.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the correlation plot.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Select relevant columns for correlation
    correlation_cols = [
        'temperature_c', 'humidity_percent', 'wind_speed_mps', 
        'elevation_feet', 'ducting_likelihood', 'ul_interference', 'cdr'
    ]
    
    corr_df = pandas_data[correlation_cols].corr()
    
    # Create heatmap
    fig = px.imshow(
        corr_df,
        text_auto=True,
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        aspect="auto",
        title="Correlation Between Environmental Factors and Network Performance"
    )
    
    fig.update_layout(
        height=600,
        width=800,
        coloraxis_colorbar=dict(title="Correlation")
    )
    
    return fig

def plot_ducting_by_time(data):
    """
    Plot the ducting likelihood by time of day and season.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the plot.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Group by hour and season, calculate average ducting likelihood
    hourly_ducting = pandas_data.groupby(['hour', 'season'])['ducting_likelihood'].mean().reset_index()
    
    fig = px.line(
        hourly_ducting, 
        x='hour', 
        y='ducting_likelihood', 
        color='season',
        title='Ducting Likelihood by Hour and Season',
        labels={
            'hour': 'Hour of Day',
            'ducting_likelihood': 'Average Ducting Likelihood',
            'season': 'Season'
        }
    )
    
    fig.update_layout(
        xaxis=dict(tickmode='linear', tick0=0, dtick=1),
        height=500,
        width=800
    )
    
    return fig

def plot_performance_by_frequency(data):
    """
    Plot performance metrics by frequency band.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the plot.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Group by frequency and calculate average performance metrics
    freq_perf = pandas_data.groupby('frequency')[['ducting_likelihood', 'ul_interference', 'cdr']].mean().reset_index()
    
    # Normalize interference for better visualization (larger absolute values are worse)
    min_interference = freq_perf['ul_interference'].min()
    max_interference = freq_perf['ul_interference'].max()
    freq_perf['normalized_interference'] = (freq_perf['ul_interference'] - min_interference) / (max_interference - min_interference)
    
    fig = make_subplots(rows=1, cols=3, 
                        subplot_titles=("Ducting Likelihood by Frequency", 
                                        "UL Interference by Frequency", 
                                        "CDR by Frequency"))
    
    # Ducting likelihood
    fig.add_trace(
        go.Bar(x=freq_perf['frequency'], y=freq_perf['ducting_likelihood'], name='Ducting Likelihood'),
        row=1, col=1
    )
    
    # UL Interference
    fig.add_trace(
        go.Bar(x=freq_perf['frequency'], y=freq_perf['ul_interference'], name='UL Interference'),
        row=1, col=2
    )
    
    # CDR
    fig.add_trace(
        go.Bar(x=freq_perf['frequency'], y=freq_perf['cdr'], name='CDR'),
        row=1, col=3
    )
    
    fig.update_layout(height=400, width=1000, title_text="Performance Metrics by Frequency Band")
    
    return fig

def plot_site_map(data):
    """
    Create an interactive map of sites colored by ducting likelihood.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the map.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Group by site to get average metrics
    site_metrics = pandas_data.groupby(['site_id', 'latitude', 'longitude'])[
        ['ducting_likelihood', 'ul_interference', 'cdr']
    ].mean().reset_index()
    
    fig = px.scatter_mapbox(
        site_metrics,
        lat='latitude',
        lon='longitude',
        color='ducting_likelihood',
        size='cdr',
        hover_name='site_id',
        hover_data=['ul_interference', 'cdr'],
        color_continuous_scale='Viridis',
        size_max=15,
        zoom=10,
        title='Site Map with Ducting Likelihood'
    )
    
    fig.update_layout(mapbox_style='open-street-map', height=600, width=800)
    
    return fig

def plot_time_series(data, site_id=None, metric='ducting_likelihood'):
    """
    Plot time series data for a specific site or all sites.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        site_id (str, optional): The ID of the site to plot. If None, plots all sites.
        metric (str, optional): The metric to plot ('ducting_likelihood', 'ul_interference', or 'cdr').
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the time series plot.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Filter data if a site ID is provided
    if site_id:
        plot_df = pandas_data[pandas_data['site_id'] == site_id].copy()
        title_site = f"for Site {site_id}"
    else:
        # Group by timestamp to get average metrics across all sites
        plot_df = pandas_data.groupby('timestamp')[[metric]].mean().reset_index()
        title_site = "Across All Sites"
    
    # Create appropriate title based on metric
    if metric == 'ducting_likelihood':
        title = f"Ducting Likelihood Over Time {title_site}"
        y_label = "Ducting Likelihood"
    elif metric == 'ul_interference':
        title = f"UL Interference Over Time {title_site}"
        y_label = "UL Interference (dBm)"
    else:  # cdr
        title = f"Call Drop Rate Over Time {title_site}"
        y_label = "Call Drop Rate"
    
    fig = px.line(
        plot_df, 
        x='timestamp', 
        y=metric,
        title=title,
        labels={'timestamp': 'Time', metric: y_label}
    )
    
    fig.update_layout(height=500, width=800)
    
    return fig

def plot_azimuth_impact(data):
    """
    Create polar plots to show the impact of azimuth on performance metrics.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the polar plot.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Group by azimuth and calculate average performance metrics
    azimuth_metrics = pandas_data.groupby('azimuth')[['ducting_likelihood', 'ul_interference', 'cdr']].mean().reset_index()
    
    fig = make_subplots(rows=1, cols=3, 
                        specs=[[{'type': 'polar'}, {'type': 'polar'}, {'type': 'polar'}]],
                        subplot_titles=("Ducting Likelihood by Azimuth", 
                                       "UL Interference by Azimuth", 
                                       "CDR by Azimuth"))
    
    # Ducting likelihood
    fig.add_trace(
        go.Scatterpolar(
            r=azimuth_metrics['ducting_likelihood'],
            theta=azimuth_metrics['azimuth'],
            mode='lines+markers',
            name='Ducting Likelihood'
        ),
        row=1, col=1
    )
    
    # Normalize UL interference for better visualization (it's negative)
    ul_normalized = -azimuth_metrics['ul_interference'] / azimuth_metrics['ul_interference'].min()
    
    # UL Interference
    fig.add_trace(
        go.Scatterpolar(
            r=ul_normalized,
            theta=azimuth_metrics['azimuth'],
            mode='lines+markers',
            name='UL Interference (Normalized)'
        ),
        row=1, col=2
    )
    
    # CDR
    fig.add_trace(
        go.Scatterpolar(
            r=azimuth_metrics['cdr'],
            theta=azimuth_metrics['azimuth'],
            mode='lines+markers',
            name='CDR'
        ),
        row=1, col=3
    )
    
    fig.update_layout(
        height=500, 
        width=1200, 
        title_text="Impact of Azimuth on Network Performance"
    )
    
    return fig

def plot_risk_analysis(data, site_id):
    """
    Create a comprehensive risk analysis visualization for a specific site.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The processed dataset.
        site_id (str): The ID of the site to analyze.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the risk analysis.
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Filter data for the specified site
    site_df = pandas_data[pandas_data['site_id'] == site_id].copy()
    
    # Create a risk score combining ducting_likelihood, ul_interference, and cdr
    # Normalize ul_interference for better combination
    site_df['norm_interference'] = (site_df['ul_interference'] - site_df['ul_interference'].min()) / \
                                 (site_df['ul_interference'].max() - site_df['ul_interference'].min())
    
    # Calculate combined risk score
    site_df['risk_score'] = (site_df['ducting_likelihood'] * 0.4 + 
                             site_df['norm_interference'] * 0.3 + 
                             site_df['cdr'] * 0.3)
    
    # Get risk by sector
    sector_risk = site_df.groupby('sector')['risk_score'].mean().reset_index()
    
    # Get risk by time of day
    hour_risk = site_df.groupby('hour')['risk_score'].mean().reset_index()
    
    # Get risk by frequency
    freq_risk = site_df.groupby('frequency')['risk_score'].mean().reset_index()
    
    # Create subplot with 3 charts
    fig = make_subplots(rows=2, cols=2, 
                       specs=[[{"type": "polar", "rowspan": 2}, {"type": "xy"}],
                              [None, {"type": "xy"}]],
                       subplot_titles=("Risk by Sector (Azimuth)", 
                                      "Risk by Time of Day",
                                      "Risk by Frequency"))
    
    # Risk by sector (polar plot)
    sectors = site_df['sector'].unique()
    sector_azimuths = {}
    
    for sector in sectors:
        sector_azimuths[sector] = site_df[site_df['sector'] == sector]['azimuth'].iloc[0]
    
    sector_risk['azimuth'] = sector_risk['sector'].map(sector_azimuths)
    
    fig.add_trace(
        go.Scatterpolar(
            r=sector_risk['risk_score'],
            theta=sector_risk['azimuth'],
            mode='markers+lines',
            marker=dict(size=12),
            name='Risk by Sector'
        ),
        row=1, col=1
    )
    
    # Risk by time of day
    fig.add_trace(
        go.Bar(
            x=hour_risk['hour'],
            y=hour_risk['risk_score'],
            name='Risk by Hour'
        ),
        row=1, col=2
    )
    
    # Risk by frequency
    fig.add_trace(
        go.Bar(
            x=freq_risk['frequency'],
            y=freq_risk['risk_score'],
            name='Risk by Frequency'
        ),
        row=2, col=2
    )
    
    fig.update_layout(
        height=700,
        width=1000,
        title_text=f"Risk Analysis for Site {site_id}",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1])
        )
    )
    
    fig.update_xaxes(title_text="Hour of Day", row=1, col=2)
    fig.update_xaxes(title_text="Frequency", row=2, col=2)
    fig.update_yaxes(title_text="Risk Score", row=1, col=2)
    fig.update_yaxes(title_text="Risk Score", row=2, col=2)
    
    return fig

def plot_forecast_result(site_id, forecast_data, risky_hours=None):
    """
    Visualize forecast results for a specific site.
    
    Args:
        site_id (str): The ID of the site to visualize.
        forecast_data (dict): The forecast data for the site.
        risky_hours (list, optional): List of dictionaries containing risky hours information.
        
    Returns:
        plotly.graph_objects.Figure: A plotly figure object containing the forecast visualization.
    """
    if not forecast_data:
        st.error(f"No forecast data available for site {site_id}")
        return None
    
    # Extract data for plotting
    timestamps = []
    temperature = []
    humidity = []
    wind_speed = []
    wind_direction = []
    risk_markers = []
    date_str = []
    
    # Ensure we're seeing all 3 days of forecast
    all_forecast_data = forecast_data
    if isinstance(forecast_data, list) and len(forecast_data) > 0 and isinstance(forecast_data[0], dict):
        # We're already working with a list of hourly forecasts
        pass
    elif isinstance(forecast_data, dict) and 'hourly' in forecast_data:
        # Extract from nested structure if needed
        all_forecast_data = forecast_data['hourly']
    
    for hour_data in all_forecast_data:
        # Skip if missing essential data
        if 'timestamp' not in hour_data or 'temperature_c' not in hour_data:
            continue
            
        try:
            dt = datetime.strptime(hour_data['timestamp'], '%Y-%m-%d %H:%M:%S')
            timestamps.append(dt)
            date_str.append(dt.strftime('%Y-%m-%d'))
            temperature.append(hour_data['temperature_c'])
            humidity.append(hour_data.get('humidity_percent', None))
            wind_speed.append(hour_data.get('wind_speed_mps', None))
            wind_direction.append(hour_data.get('wind_direction_deg', None))
            
            # Initialize all hours as non-risky
            risk_markers.append(0)
        except (ValueError, KeyError) as e:
            print(f"Error processing forecast data: {e}")
            continue
    
    # Check if we have data to plot
    if not timestamps:
        st.error(f"No valid forecast data available for site {site_id}")
        return None
        
    # Mark risky hours if provided
    if risky_hours:
        for risky_hour in risky_hours:
            try:
                risky_timestamp = datetime.strptime(risky_hour['timestamp'], '%Y-%m-%d %H:%M:%S')
                for i, timestamp in enumerate(timestamps):
                    if timestamp == risky_timestamp:
                        risk_markers[i] = 1
                        break
            except (ValueError, KeyError) as e:
                print(f"Error processing risky hour: {e}")
                continue
    
    # Get unique dates to highlight different days
    unique_dates = sorted(set(date_str))
    date_colors = px.colors.qualitative.Safe
    
    # Create figure with subplots
    fig = make_subplots(
        rows=4, cols=1, 
        shared_xaxes=True,
        subplot_titles=(
            "Temperature (°C)", 
            "Humidity (%)", 
            "Wind Speed (m/s)",
            "Risk Status"
        ),
        vertical_spacing=0.08
    )
    
    # Add vertical separators for each day
    if len(unique_dates) > 1:
        for date_idx, date in enumerate(unique_dates[1:], 1):
            date_boundary = datetime.strptime(f"{date} 00:00:00", '%Y-%m-%d %H:%M:%S')
            for row in range(1, 5):
                fig.add_vline(
                    x=date_boundary, 
                    line=dict(color="gray", width=1, dash="dash"),
                    row=row, col=1
                )
    
    # Temperature subplot with day coloring
    for date_idx, date in enumerate(unique_dates):
        # Filter data for this date
        date_mask = [d == date for d in date_str]
        date_timestamps = [t for t, mask in zip(timestamps, date_mask) if mask]
        date_temperature = [t for t, mask in zip(temperature, date_mask) if mask]
        
        if date_timestamps:
            color = date_colors[date_idx % len(date_colors)]
            fig.add_trace(
                go.Scatter(
                    x=date_timestamps, 
                    y=date_temperature, 
                    mode='lines+markers', 
                    name=f'Temp ({date})',
                    line=dict(color=color),
                    showlegend=True
                ),
                row=1, col=1
            )
    
    # Humidity subplot
    fig.add_trace(
        go.Scatter(x=timestamps, y=humidity, mode='lines+markers', name='Humidity', line=dict(color='blue')),
        row=2, col=1
    )
    
    # Wind speed subplot
    fig.add_trace(
        go.Scatter(x=timestamps, y=wind_speed, mode='lines+markers', name='Wind Speed', line=dict(color='orange')),
        row=3, col=1
    )
    
    # Risk status subplot with customized markers
    fig.add_trace(
        go.Scatter(
            x=timestamps, 
            y=risk_markers,
            mode='markers',
            marker=dict(
                size=15,
                color=risk_markers,
                colorscale=[[0, 'green'], [1, 'red']],
                showscale=False,
                symbol='circle',
                line=dict(width=2, color='black')
            ),
            name='Risk Status'
        ),
        row=4, col=1
    )
    
    # Count the number of days in the forecast
    day_count = len(unique_dates)
    
    # Add day labels at the top of the graph
    for i, day in enumerate(unique_dates):
        # Convert to datetime for better formatting
        day_dt = datetime.strptime(day, '%Y-%m-%d')
        day_label = day_dt.strftime('%a, %b %d')  # e.g., "Mon, May 07"
        
        # Find center position for this day's label
        if i < len(unique_dates) - 1:
            next_day = datetime.strptime(unique_dates[i+1], '%Y-%m-%d')
            center_time = day_dt + (next_day - day_dt) / 2
        else:
            # For the last day, use the midpoint between first and last timestamp of that day
            day_timestamps = [t for t, d in zip(timestamps, date_str) if d == day]
            if len(day_timestamps) > 1:
                center_time = day_timestamps[0] + (day_timestamps[-1] - day_timestamps[0]) / 2
            else:
                center_time = day_dt + timedelta(hours=12)  # Default to noon
                
        # Add annotation for the day
        fig.add_annotation(
            x=center_time,
            y=1.15,
            text=f"<b>{day_label}</b>",
            showarrow=False,
            xref="x",
            yref="paper",
            font=dict(size=14)
        )
    
    fig.update_layout(
        height=900,  # Make taller to accommodate the day labels
        width=1000,
        title_text=f"3-Day Forecast and Risk Analysis for Site {site_id}",
        title_font=dict(size=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5
        ),
        margin=dict(t=80, b=100)  # Increase top margin for day labels
    )
    
    # Update x-axis to show clearer time labels
    fig.update_xaxes(
        tickformat="%H:%M",  # Show hour:minute
        tickangle=45,
        title_text="Time (3-Day Forecast)"
    )
    
    fig.update_yaxes(title_text="Temperature (°C)", row=1, col=1)
    fig.update_yaxes(title_text="Humidity (%)", row=2, col=1)
    fig.update_yaxes(title_text="Wind Speed (m/s)", row=3, col=1)
    fig.update_yaxes(
        title_text="Risk Status", 
        row=4, col=1, 
        tickvals=[0, 1], 
        ticktext=['Safe', 'Risk'],
        range=[-0.1, 1.1]  # Add some padding
    )
    
    return fig

def plot_time_series(data, metric='ducting_likelihood', site_id=None):
    """
    Plot a time series for a specific metric.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset to plot
        metric (str): The metric to plot
        site_id (str, optional): The site ID, used for the plot title
    
    Returns:
        plotly.graph_objects.Figure: A plotly figure object
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Default title if site_id not provided
    title = f"{metric.replace('_', ' ').title()} Over Time"
    if site_id:
        title += f" for {site_id}"
    
    # Create the figure
    fig = px.line(
        pandas_data, 
        x='timestamp', 
        y=metric,
        title=title,
        labels={
            'timestamp': 'Time', 
            metric: {
                "ducting_likelihood": "Ducting Likelihood",
                "ul_interference": "UL Interference (dBm)",
                "cdr": "Call Drop Rate",
                "throughput": "Throughput (Mbps)"
            }.get(metric, metric.replace('_', ' ').title())
        }
    )
    
    # Add some styling
    fig.update_layout(
        hovermode="x unified",
        xaxis=dict(
            showgrid=True,
            gridcolor='rgba(230, 230, 230, 0.8)'
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='rgba(230, 230, 230, 0.8)'
        ),
        plot_bgcolor='rgba(255, 255, 255, 1)'
    )
    
    return fig

def plot_correlation_heatmap(data):
    """
    Create a correlation heatmap for numerical columns.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset
    
    Returns:
        matplotlib.figure.Figure: A matplotlib figure object
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Select only numeric columns
    numeric_data = pandas_data.select_dtypes(include=[np.number])
    
    # Calculate correlation matrix
    corr_matrix = numeric_data.corr()
    
    # Create heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap='coolwarm',
        vmin=-1, 
        vmax=1, 
        center=0,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .8},
        annot=True, 
        fmt=".2f"
    )
    plt.title('Correlation Heatmap of Numeric Variables', fontsize=16, pad=20)
    plt.tight_layout()
    
    return plt.gcf()

def convert_fig_to_base64(fig):
    """
    Convert a matplotlib figure to a base64 encoded string.
    
    Args:
        fig: A matplotlib figure object
    
    Returns:
        str: A base64 encoded string of the figure
    """
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)  # Close the figure to free memory
    return img_str

def plot_environmental_correlation(data, env_factor, metric='ducting_likelihood'):
    """
    Plot correlation between an environmental factor and a metric.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset
        env_factor (str): The environmental factor column
        metric (str): The metric to correlate with
    
    Returns:
        plotly.graph_objects.Figure: A plotly figure object
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Create scatter plot
    fig = px.scatter(
        pandas_data, 
        x=env_factor, 
        y=metric,
        title=f"{metric.replace('_', ' ').title()} vs {env_factor.replace('_', ' ').title()}",
        trendline="ols",
        labels={
            env_factor: env_factor.replace('_', ' ').title(),
            metric: metric.replace('_', ' ').title()
        }
    )
    
    # Add some styling
    fig.update_layout(
        hovermode="closest",
        plot_bgcolor='rgba(255, 255, 255, 1)'
    )
    
    return fig

def plot_ducting_heatmap(data, x_col='hour', y_col='month'):
    """
    Create a heatmap of ducting likelihood by two dimensions (e.g., hour vs month).
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset
        x_col (str): The column to use for the x-axis
        y_col (str): The column to use for the y-axis
    
    Returns:
        plotly.graph_objects.Figure: A plotly figure object
    """
    # Group by the two dimensions and calculate mean ducting likelihood
    if is_polars_dataframe(data):
        pivot_data = data.group_by([y_col, x_col]).agg([
            pl.col("ducting_likelihood").mean().alias("ducting_likelihood")
        ])
        # Convert to pandas for pivot
        pivot_data = convert_polars_to_pandas(pivot_data)
        # Create pivot table
        heatmap_data = pivot_data.pivot(index=y_col, columns=x_col, values='ducting_likelihood')
    else:
        # Create pivot table directly with pandas
        heatmap_data = data.pivot_table(
            values='ducting_likelihood', 
            index=y_col, 
            columns=x_col, 
            aggfunc='mean'
        )
    
    # Create heatmap
    fig = px.imshow(
        heatmap_data,
        labels=dict(
            x=x_col.title(), 
            y=y_col.title(), 
            color="Ducting Likelihood"
        ),
        x=heatmap_data.columns,
        y=heatmap_data.index,
        color_continuous_scale="RdBu_r",
        title=f"Ducting Likelihood Heatmap by {x_col.title()} and {y_col.title()}"
    )
    
    # Update layout
    fig.update_layout(
        xaxis_title=x_col.title(),
        yaxis_title=y_col.title(),
        coloraxis_colorbar=dict(title="Ducting<br>Likelihood")
    )
    
    return fig

def plot_metric_comparison(data, site_id=None, metrics=None):
    """
    Plot multiple metrics on the same timeline for comparison.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset
        site_id (str, optional): The site ID, used for filtering and title
        metrics (list, optional): List of metrics to plot. Defaults to ['ducting_likelihood', 'ul_interference', 'cdr']
    
    Returns:
        plotly.graph_objects.Figure: A plotly figure object
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        pandas_data = convert_polars_to_pandas(data)
    
    # Default metrics if not provided
    if metrics is None:
        metrics = ['ducting_likelihood', 'ul_interference', 'cdr']
    
    # Filter by site_id if provided
    if site_id is not None:
        pandas_data = pandas_data[pandas_data['site_id'] == site_id]
    
    # Create figure with secondary y-axis
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add traces for each metric
    for i, metric in enumerate(metrics):
        # Decide if this metric should use secondary y-axis
        # Use secondary axis for metrics with different scales
        use_secondary_y = i > 0
        
        fig.add_trace(
            go.Scatter(
                x=pandas_data['timestamp'],
                y=pandas_data[metric],
                name=metric.replace('_', ' ').title(),
                line=dict(width=2)
            ),
            secondary_y=use_secondary_y
        )
    
    # Set title
    title = "Metric Comparison Over Time"
    if site_id:
        title += f" for {site_id}"
    
    # Update layout
    fig.update_layout(
        title=title,
        hovermode="x unified",
        plot_bgcolor='rgba(255, 255, 255, 1)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Update axis labels
    fig.update_xaxes(title_text="Time")
    fig.update_yaxes(title_text=metrics[0].replace('_', ' ').title(), secondary_y=False)
    if len(metrics) > 1:
        fig.update_yaxes(title_text=metrics[1].replace('_', ' ').title(), secondary_y=True)
    
    return fig

def plot_site_map(data, metric='ducting_likelihood'):
    """
    Plot a geographical map showing sites colored by a metric.
    
    Args:
        data (pd.DataFrame or pl.DataFrame): The dataset containing site information with lat/lon
        metric (str): The metric to use for coloring
    
    Returns:
        plotly.graph_objects.Figure: A plotly figure object
    """
    # Convert to pandas for visualization if needed
    pandas_data = data
    if is_polars_dataframe(data):
        # Group by site_id and calculate mean of the metric
        site_data_pl = data.group_by("site_id").agg([
            pl.col("latitude").first().alias("latitude"),
            pl.col("longitude").first().alias("longitude"),
            pl.col(metric).mean().alias(metric)
        ])
        pandas_data = convert_polars_to_pandas(site_data_pl)
    else:
        # Group by site_id and calculate mean of the metric and first lat/lon
        pandas_data = data.groupby('site_id').agg({
            'latitude': 'first',
            'longitude': 'first',
            metric: 'mean'
        }).reset_index()
    
    # Create map
    fig = px.scatter_mapbox(
        pandas_data,
        lat="latitude",
        lon="longitude",
        color=metric,
        size=metric,
        hover_name="site_id",
        color_continuous_scale="RdYlGn_r",
        size_max=15,
        zoom=10,
        title=f"Site Map Colored by {metric.replace('_', ' ').title()}"
    )
    
    # Use OpenStreetMap
    fig.update_layout(mapbox_style="open-street-map")
    
    # Adjust margins
    fig.update_layout(margin={"r":0,"t":50,"l":0,"b":0})
    
    return fig
