import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
import logging

# Updated imports
from src.utils.data_utils import load_forecasts, map_city_to_site, convert_forecast_units
from src.agents.ducting_prediction_agent import DuctingPredicitonAgent
from src.agents.remediation_agent import RemediationAgent

from paths import Paths

logger = logging.getLogger(__name__)

KB_FILE_NAME = '4G_Performance_KnowledgeBase.md'

def get_recommendations(data, forecasts=None, llm_model='openai'):
    
    # Validate supported LLM models
    supported_llms = ["openai", "gemini"]
    if llm_model not in supported_llms:
        logger.error("Unsupported LLM model.")
        raise Exception("Unsupported LLM model.")

    # Check the dataset availability
    if data is None:
        logger.error("No data available for analysis.")
        raise Exception("No data available for analysis.")
    
    if forecasts is None:
        logger.error("No weather forecast data available.")
        raise Exception("No weather forecast data available.")
    
    # if forecasts is None:
    #     # Load default forecasts
    #     forecasts = load_forecasts()
    #     if forecasts:
    #         logger.info("Default forecast data loaded successfully!")
    #     if forecasts is None:
    #         logger.error("Error loading default forecast data. Please check the file path.")
    #         raise Exception("Error loading default forecast data.")
    # else:
    #     try:
    #         forecasts = json.loads(uploaded_forecast.getvalue().decode('utf-8'))
    #         logger.info("Input forecast data loaded successfully!")
    #     except Exception as e:
    #         logger.error(f"Error loading input forecast data: {e}")
    #         raise Exception(f"Error loading forecast data. {e}")
    

    # Load knowledge base directly
    kb_file_path = os.path.join(Paths.KB_RESOURCES_DIR, Paths.KB_FILE_NAME)
    try:
        with open(kb_file_path, 'r', encoding='utf-8') as f:
            knowledge_base = f.read()
    except Exception as e:
        logger.error(f"Error loading knowledge base: {str(e)}")
        knowledge_base = None
        return
    
    # Convert forecast units if needed
    forecasts = convert_forecast_units(forecasts)
    
    # Map cities to sites
    city_to_site = map_city_to_site(forecasts, data)
    
    # Initialize agents
    ducting_prediciton_agent = DuctingPredicitonAgent(llm_model=llm_model)
    remediation_agent = RemediationAgent(llm_model=llm_model)
    
    # Initialize results storage
    results = []
    
    # Process each city and site
    total_sites = sum(len(sites) for sites in city_to_site.values())
    processed_sites = 0
    
    for city, sites in city_to_site.items():

        # Flatten forecasts of a city
        city_flatten_forecasts = [item for sub_list in forecasts.get(city, []) for item in sub_list]

        city_forecasts = city_flatten_forecasts ## Can be adjusted

        if not city_forecasts:
            logger.warning(f"No forecast data available for {city}")
            continue
        
        for site_id in sites:
            # Filter data for this site
            site_data = data[data['site_id'] == site_id]
            latitude = site_data["latitude"].iloc[0]
            longitude = site_data["longitude"].iloc[0]
            
            if site_data.empty:
                logger.warning(f"No historical data available for site {site_id}")
                continue
            
            # Predict ducting likelihood
            # Calculate naive likelihood based on historical data before calling LLM
            site_avg_likelihood = site_data['ducting_likelihood'].mean() * 100 if not site_data.empty else 0
                
            # Call the LLM for advanced prediction
            ducting_forecast = ducting_prediciton_agent.predict_ducting(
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
                remediation_result = remediation_agent.get_recommendations(
                    site_id=site_id,
                    site_data=site_data,
                    ducting_forecast=ducting_forecast,
                    knowledge_base=knowledge_base
                )
                recommendations = remediation_result.get('recommendations', {})

            recommendation_list = []
            for timestamp, recommendations in recommendations.items():
                recommendation_list.append(
                    {
                        "TimeStamp" : timestamp,
                        "Recommendations" : recommendations
                    }
                )
            
            reasons_list = []
            for risk_hour in ducting_forecast.get("risky_hours", []):
                reasons_list.append(
                    {
                        "TimeStamp" : risk_hour.get("timestamp", ""),
                        "Reason" : risk_hour.get("comprehensive_justification", "")
                    }
                )
            
            # Add to results with enhanced metadata
            results.append(
                {
                    'SiteID': site_id,
                    'Latitude' : latitude,
                    'Longtitude' : longitude,
                    'RemediationPlan': recommendation_list,
                    'Reason' : reasons_list
                }
            )
    
    if results:
        # Save results to a JSON file for future reference
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        os.makedirs(Paths.RECOMMENDATIONS_OUTPUTS_DIR, exist_ok=True)
        results_file = os.path.join(Paths.RECOMMENDATIONS_OUTPUTS_DIR, f"ducting_analysis_{timestamp}.json")
        try:
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
        except Exception as e:
            logger.error(f"Error while saving recommendations. {e}")
            raise Exception(f"Error while saving recommendations. {e}")
        
    return results
