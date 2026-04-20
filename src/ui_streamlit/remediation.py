import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

# Updated imports
from src.utils.data_utils import load_forecasts, map_city_to_site, convert_forecast_units
from src.agents.ducting_prediction_agent import DuctingPredicitonAgent
from src.agents.remediation_agent import RemediationAgent
from src.ui_utils.visualization_utils import plot_forecast_result

from paths import Paths

def remediation_recommendations_tab(data, uploaded_forecast=None):
    """
    Render the Remediation Recommendations tab in the Streamlit app.
    
    Args:
        data (pd.DataFrame): The historical dataset to analyze.
        uploaded_forecast (file): Optional uploaded forecast file.
    """
    st.header("🔧 Remediation Recommendations")
    

    # Check the dataset availability
    if data is None:
        st.error("No data available for analysis. Please check the Data Overview tab.")
        return
    

    # Allow uploading custom forecast data
    st.subheader("Forecast Data")
    
    if uploaded_forecast is None:
        # Load default forecasts
        forecasts = load_forecasts()
        if forecasts:
            st.success("Default forecast data loaded successfully!")
        if forecasts is None:
            st.error("Error loading default forecast data. Please check the file path.")
            return
    else:
        try:
            forecasts = json.loads(uploaded_forecast.getvalue().decode('utf-8'))
            st.success("Input forecast data loaded successfully!")
        except Exception as e:
            st.error(f"Error loading input forecast data: {e}")
            return
    

    # Load knowledge base directly
    kb_file_path = os.path.join(Paths.KB_RESOURCES_DIR, '4G_Performance_KnowledgeBase.md')
    try:
        with open(kb_file_path, 'r', encoding='utf-8') as f:
            knowledge_base = f.read()
    except Exception as e:
        st.error(f"Error loading knowledge base: {str(e)}")
        knowledge_base = None
        return
    
    
    # Convert forecast units if needed
    forecasts = convert_forecast_units(forecasts)
    
    # Map cities to sites
    city_to_site = map_city_to_site(forecasts, data)
    
    # LLM model selection for analysis
    llm_model = st.radio(
        "Select LLM Model for Analysis",
        ["openai", "gemini"],
        horizontal=True,
        format_func=lambda x: x.capitalize()
    )
    
    # Create analysis button
    if st.button("Analyze Ducting Risk and Generate Recommendations"):
        # Initialize agents
        ducting_agent = DuctingPredicitonAgent(llm_model=llm_model)
        remediation_agent = RemediationAgent(llm_model=llm_model)
        
        # Create a placeholder for the results
        results_placeholder = st.empty()
        
        # Initialize the progress bar
        progress_bar = st.progress(0)
        
        # Initialize results storage
        results = []
        
        # Process each city and site
        total_sites = sum(len(sites) for sites in city_to_site.values())
        processed_sites = 0
        
        for city, sites in city_to_site.items():
            st.write(f"Analyzing forecast for {city.capitalize()}...")

            # Flatten forecasts of a city
            city_flatten_forecasts = [item for sub_list in forecasts.get(city, []) for item in sub_list]

            # Get forecast data for this city ??????????????????????????????????????????????????????????
            # city_forecasts = forecasts.get(city, [])[0] if forecasts.get(city, []) else []
            city_forecasts = city_flatten_forecasts ## Can be adjusted

            if not city_forecasts:
                st.warning(f"No forecast data available for {city}")
                continue
            
            for site_id in sites:
                # Filter data for this site
                site_data = data[data['site_id'] == site_id]
                
                if site_data.empty:
                    st.warning(f"No historical data available for site {site_id}")
                    continue
                
                # Predict ducting likelihood
                with st.spinner(f"Predicting ducting likelihood for site {site_id}..."):
                    # Calculate naive likelihood based on historical data before calling LLM
                    site_avg_likelihood = site_data['ducting_likelihood'].mean() * 100 if not site_data.empty else 0
                    
                    # Call the LLM for advanced prediction
                    ducting_forecast = ducting_agent.predict_ducting(
                        site_id=site_id,
                        site_data=site_data,
                        forecast_data=city_forecasts,
                        knowledge_base=knowledge_base
                    )
                    
                    # If LLM returned a very low or zero likelihood but historical data suggests otherwise,
                    # ensure we're showing a reasonable value
                    if ducting_forecast.get('overall_likelihood_percentage', 0) < 5 and site_avg_likelihood > 20:
                        # Use a weighted blend of historical and predicted likelihood
                        ducting_forecast['overall_likelihood_percentage'] = min(site_avg_likelihood * 0.5, 60) 
                        ducting_forecast['risk_summary'] = f"Based primarily on historical patterns as current conditions appear neutral. Historical average: {site_avg_likelihood:.1f}%"
                
                # Generate remediation recommendations if there's a risk
                recommendations = {}
                if ducting_forecast.get('potential_risk', 0) == 1 and ducting_forecast.get('risky_hours', []):
                    with st.spinner(f"Generating remediation recommendations for site {site_id}..."):
                        remediation_result = remediation_agent.get_recommendations(
                            site_id=site_id,
                            site_data=site_data,
                            ducting_forecast=ducting_forecast,
                            knowledge_base=knowledge_base
                        )
                        recommendations = remediation_result.get('recommendations', {})
                
                # Add enhanced metadata to results
                # Ensure we're keeping only essential forecast data to avoid large result files
                # and ensure 3 days of data is properly handled
                forecast_summary = []
                
                # Process forecast data to ensure 3 days are included
                forecast_timestamps = set()
                for hour_data in city_forecasts:
                    if 'timestamp' in hour_data:
                        try:
                            # Keep track of unique dates in the forecast
                            date_str = hour_data['timestamp'].split(' ')[0]
                            forecast_timestamps.add(date_str)
                            
                            # Include in summary with essential fields only
                            forecast_summary.append({
                                'timestamp': hour_data['timestamp'],
                                'temperature_c': hour_data.get('temperature_c', 0),
                                'humidity_percent': hour_data.get('humidity_percent', 0),
                                'wind_speed_mps': hour_data.get('wind_speed_mps', 0),
                                'wind_direction_deg': hour_data.get('wind_direction_deg', 0)
                            })
                        except (KeyError, IndexError, ValueError) as e:
                            print(f"Error processing forecast timestamp: {e}")
                    
                # Record the dates included in forecast for debugging
                forecast_dates = sorted(list(forecast_timestamps))
                
                # Add to results with enhanced metadata
                results.append({
                    'site_id': site_id,
                    'city': city,
                    'forecast_data': forecast_summary,
                    'forecast_dates': forecast_dates,
                    'forecast_days_count': len(forecast_dates),
                    'ducting_forecast': ducting_forecast,
                    'recommendations': recommendations,
                    'historical_data_sample_size': len(site_data)
                })
                
                # Update progress
                processed_sites += 1
                progress_bar.progress(processed_sites / total_sites)
        
        # Clear the progress bar
        progress_bar.empty()
        
        # Display results
        if results:
            # Save results to a JSON file for future reference
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            os.makedirs(Paths.RECOMMENDATIONS_OUTPUTS_DIR, exist_ok=True)
            results_file = os.path.join(Paths.RECOMMENDATIONS_OUTPUTS_DIR, f"ducting_analysis_{timestamp}.json")
            try:
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=2)
            except Exception as e:
                raise Exception(f"Error while saving recommendations. {e}")
            
            st.success(f"Analysis completed! Results saved to {results_file}")
            
            # Display results as cards
            st.subheader("Analysis Results")
            
            # Group results by risk status
            risky_sites = [r for r in results if r['ducting_forecast'].get('potential_risk', 0) == 1]
            safe_sites = [r for r in results if r['ducting_forecast'].get('potential_risk', 0) == 0]
            
            # Show summary
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Sites at Risk", f"{len(risky_sites)} / {len(results)}")
            with col2:
                st.metric("Safe Sites", f"{len(safe_sites)} / {len(results)}")
            
            # Display risky sites first
            if risky_sites:
                st.markdown("### 🚨 Sites at Risk")
                
                for result in risky_sites:
                    site_id = result['site_id']
                    city = result['city'].capitalize()
                    ducting_forecast = result['ducting_forecast']
                    risky_hours = ducting_forecast.get('risky_hours', [])
                    recommendations = result['recommendations']
                    
                    # Create an expander for each site
                    with st.expander(f"🔴 Site {site_id} ({city}) - RISK DETECTED", expanded=True):
                        # Display basic site info
                        site_data = data[data['site_id'] == site_id]
                        site_info = site_data.iloc[0] if not site_data.empty else None
                        
                        # Display likelihood and risk summary in a prominent card
                        likelihood_percentage = ducting_forecast.get('overall_likelihood_percentage', 0)
                        risk_summary = ducting_forecast.get('risk_summary', 'No risk summary available')
                        historical_comparison = ducting_forecast.get('historical_comparison', 'No historical comparison available')
                        
                        # Calculate a confidence level based on data quality
                        has_history = 'No historical data available' not in historical_comparison
                        has_risk_details = ducting_forecast.get('risky_hours', [])
                        forecast_days = result.get('forecast_days_count', 0)
                        
                        confidence_level = "High" if has_history and forecast_days >= 3 else \
                                          "Medium" if has_history or forecast_days >= 2 else "Low"
                        
                        # For debugging: show important metadata
                        forecast_dates = result.get('forecast_dates', [])
                        forecast_dates_str = ", ".join(forecast_dates) if forecast_dates else "Unknown"
                        
                        # Create a custom styled card for risk summary with more details
                        st.markdown(
                            f"""
                            <div style="padding:1rem; background-color:#ffebee; border-radius:0.5rem; margin-bottom:1rem;">
                                <h4 style="margin-top:0;">Risk Assessment</h4>
                                <div style="display:flex; margin-bottom:0.5rem;">
                                    <div style="font-size:2rem; font-weight:bold; margin-right:1rem;">{likelihood_percentage:.1f}%</div>
                                    <div>
                                        <div>Ducting Likelihood</div>
                                        <div style="font-size:0.8rem; color:#666;">Confidence: {confidence_level}</div>
                                    </div>
                                </div>
                                <p style="margin-bottom:0.5rem;"><strong>Summary:</strong> {risk_summary}</p>
                                <p style="margin-bottom:0.5rem;"><strong>Historical Comparison:</strong> {historical_comparison}</p>
                                <p style="font-size:0.8rem; color:#666; margin-bottom:0;">Forecast Period: {forecast_dates_str}</p>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )
                        
                        # Basic site metrics
                        if site_info is not None:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Location", f"{site_info['latitude']:.4f}, {site_info['longitude']:.4f}")
                            with col2:
                                st.metric("Elevation", f"{site_info['elevation_feet']} feet")
                            with col3:
                                st.metric("Historical Ducting", f"{site_data['ducting_likelihood'].mean():.2%}")
                        
                        # Display 3-day forecast of risky hours
                        st.markdown("#### Forecasted Risky Hours (3-Day Outlook)")
                        
                        if not risky_hours:
                            st.info("No specific risky hours identified despite overall risk")
                        else:
                            # Group hours by day for better organization
                            days_hours = {}
                            for hour in risky_hours:
                                timestamp = hour['timestamp']
                                day = timestamp.split(' ')[0]  # Extract date portion
                                if day not in days_hours:
                                    days_hours[day] = []
                                days_hours[day].append(hour)
                            
                            # Display by day
                            for day, hours in days_hours.items():
                                st.subheader(f"📅 {day}")
                                for hour in hours:
                                    time_part = hour['timestamp'].split(' ')[1]  # Extract time portion
                                    st.markdown(f"**⏰ {time_part}**")
                                    st.markdown(hour['comprehensive_justification'])
                                    st.markdown("---")
                        
                        # Display recommendations
                        if recommendations:
                            st.markdown("#### Recommended Actions")
                            
                            for timestamp, actions in recommendations.items():
                                st.markdown(f"**For {timestamp}:**")
                                for i, action in enumerate(actions):
                                    st.markdown(f"{i+1}. {action}")
                                st.markdown("---")
                        
                        # Display forecast visualization
                        st.markdown("#### Forecast Visualization")
                        forecast_fig = plot_forecast_result(site_id, result['forecast_data'], risky_hours)
                        if forecast_fig:
                            st.plotly_chart(forecast_fig, use_container_width=True)
            
            # Display safe sites
            if safe_sites:
                st.markdown("### ✅ Safe Sites")
                
                for result in safe_sites:
                    site_id = result['site_id']
                    city = result['city'].capitalize()
                    
                    # Create an expander for each site
                    with st.expander(f"🟢 Site {site_id} ({city}) - No Risk Detected"):
                        # Display basic site info
                        site_data = data[data['site_id'] == site_id]
                        site_info = site_data.iloc[0] if not site_data.empty else None
                        
                        # Extract the enhanced data if available
                        likelihood_percentage = ducting_forecast.get('overall_likelihood_percentage', 0)
                        historical_comparison = ducting_forecast.get('historical_comparison', 'No historical comparison available')
                        
                        # Calculate confidence level for safe sites too
                        has_history = 'No historical data available' not in historical_comparison
                        forecast_days = result.get('forecast_days_count', 0)
                        confidence_level = "High" if has_history and forecast_days >= 3 else \
                                          "Medium" if has_history or forecast_days >= 2 else "Low"
                        forecast_dates = result.get('forecast_dates', [])
                        forecast_dates_str = ", ".join(forecast_dates) if forecast_dates else "Unknown"
                        
                        # Create a custom styled card for safe site with more details
                        st.markdown(
                            f"""
                            <div style="padding:1rem; background-color:#ebfaeb; border-radius:0.5rem; margin-bottom:1rem;">
                                <h4 style="margin-top:0;">Risk Assessment</h4>
                                <div style="display:flex; margin-bottom:0.5rem;">
                                    <div style="font-size:2rem; font-weight:bold; margin-right:1rem;">{likelihood_percentage:.1f}%</div>
                                    <div>
                                        <div>Ducting Likelihood</div>
                                        <div style="font-size:0.8rem; color:#666;">Confidence: {confidence_level}</div>
                                    </div>
                                </div>
                                <p style="margin-bottom:0.5rem;"><strong>Analysis:</strong> No significant ducting risk for this site based on the current 3-day forecast.</p>
                                <p style="margin-bottom:0.5rem;"><strong>Historical Comparison:</strong> {historical_comparison}</p>
                                <p style="font-size:0.8rem; color:#666; margin-bottom:0;">Forecast Period: {forecast_dates_str}</p>
                            </div>
                            """, 
                            unsafe_allow_html=True
                        )
                        
                        if site_info is not None:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Location", f"{site_info['latitude']:.4f}, {site_info['longitude']:.4f}")
                            with col2:
                                st.metric("Elevation", f"{site_info['elevation_feet']} feet")
                            with col3:
                                st.metric("Historical Ducting", f"{site_data['ducting_likelihood'].mean():.2%}")
                        
                        # Display forecast visualization
                        st.markdown("#### Forecast Visualization")
                        forecast_fig = plot_forecast_result(site_id, result['forecast_data'])
                        if forecast_fig:
                            st.plotly_chart(forecast_fig, use_container_width=True)
        else:
            st.warning("No results generated. Please check your data and try again.")
    else:
        # Display information about this tab
        st.info("""
        This tab analyzes three-day weather forecast data to predict potential ducting effects and provides remediation recommendations.
        
        The enhanced analysis process includes:
        1. Analyzing 3-day forecast data for each site
        2. Comparing current conditions with historical data from the same period last year
        3. Calculating ducting likelihood percentages with detailed justification
        4. Identifying specific risky hours across the 3-day forecast period
        5. Generating targeted remediation recommendations for at-risk sites
        
        Click the "Analyze" button to start the process. This may take a few minutes depending on the number of sites.
        """)
        
        # Show a sample of the forecast data
        st.subheader("Sample Forecast Data")
        
        # Pick a random city from the forecast data
        if forecasts:
            sample_city = st.selectbox("Sample forecast for :", list(forecasts.keys()), index=0)
            sample_forecast = forecasts[sample_city][0][:5]  # First 5 hours
            
            # Convert to DataFrame for display
            sample_df = pd.DataFrame(sample_forecast)
            
            # Display the sample
            # st.write(f"Sample forecast for {sample_city.capitalize()}:")
            st.dataframe(sample_df, use_container_width=True)
            
            # Show city to site mapping
            st.subheader("City to Site Mapping")
            
            mapping_data = []
            for city, sites in city_to_site.items():
                for site in sites:
                    mapping_data.append({"City": city.capitalize(), "Mapped Site": site})
            
            mapping_df = pd.DataFrame(mapping_data)
            st.dataframe(mapping_df, use_container_width=True)
