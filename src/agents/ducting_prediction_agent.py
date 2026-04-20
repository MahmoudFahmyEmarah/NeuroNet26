import os
import json
from datetime import datetime
import pandas as pd
import time
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from typing import List, Dict
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.callbacks.base import BaseCallbackHandler
import logging

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Create a callback handler to log prompts and responses
class LLMLoggingHandler(BaseCallbackHandler):
    def __init__(self, agent_type="ducting"):
        self.agent_type = agent_type
        
    def on_llm_start(self, serialized, prompts, **kwargs):
        """Print the prompt when LLM starts."""
        print(f"\n{'='*50}\n{self.agent_type.upper()} AGENT - LLM REQUEST - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*50}")
        for i, prompt in enumerate(prompts):
            print(f"\nPROMPT {i+1}:\n{prompt}\n")
        print(f"{'='*50}")
    
    def on_llm_end(self, response, **kwargs):
        """Print the response when LLM ends."""
        print(f"\n{'='*50}\n{self.agent_type.upper()} AGENT - LLM RESPONSE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*50}")
        print(f"\n{response.generations[0][0].text}\n")
        print(f"{'='*50}\n")

class RiskyHour(BaseModel):
    """Schema for a risky hour."""
    timestamp: str = Field(description="The timestamp of the risky hour in 'YYYY-MM-DD HH:MM:SS' format")
    comprehensive_justification: str = Field(description="Detailed explanation of why this hour is risky")
    
    # Use Pydantic v2 schema method
    @classmethod
    def schema(cls):
        return cls.model_json_schema()

class DuctingForecastOutput(BaseModel):
    """Schema for ducting forecast output."""
    site_id: str = Field(description="The ID of the site")
    potential_risk: int = Field(description="Binary indicator (0 or 1) of potential risk at the site")
    overall_likelihood_percentage: float = Field(description="Overall percentage likelihood of ducting occurring at the site across the forecast period (0-100)")
    risk_summary: str = Field(description="A brief summary of the ducting risk, including key factors")
    historical_comparison: str = Field(description="Comparison with historical patterns for this site during the same period")
    risky_hours: List[RiskyHour] = Field(description="List of risky hours with explanations")
    
    # Use Pydantic v2 schema method
    @classmethod
    def schema(cls):
        return cls.model_json_schema()

class DuctingPredicitonAgent:
    """
    Agent for predicting ducting likelihood and explaining the results.
    """
    
    def __init__(self, llm_model="openai"):
        """
        Initialize the ducting agent.
        
        Args:
            llm_model (str): The LLM model to use ('openai' or 'gemini').
        """
        self.llm_model = llm_model
        # Create the logging handler for this agent
        self.logging_handler = LLMLoggingHandler(agent_type="ducting")
        self.llm = self._initialize_llm()
        self.parser = PydanticOutputParser(pydantic_object=DuctingForecastOutput)

    def _initialize_llm(self):
        """
        Initialize the LLM based on the selected model.
        
        Returns:
            The initialized LLM.
        """
        if self.llm_model == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not found in environment variables")
            
            return ChatOpenAI(
                model="gpt-4.1",
                temperature=0.2,
                api_key=api_key,
                callbacks=[self.logging_handler]
            )
        elif self.llm_model == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("Gemini API key not found in environment variables")
            
            genai.configure(api_key=api_key)
            return ChatGoogleGenerativeAI(
                model="gemini-2.0-flash",
                temperature=0.2,
                google_api_key=api_key,
                # callbacks=[self.logging_handler]
            )
        else:
            raise ValueError(f"Unsupported LLM model: {self.llm_model}")

    def create_template(self, knowledge_base):
        """
        Create the prompt template for ducting prediction.
        
        Args:
            knowledge_base (str): The knowledge base content.
            
        Returns:
            ChatPromptTemplate: The prompt template.
        """
        
        # Build the template directly with no Python string formatting
        template = ChatPromptTemplate.from_messages([
            ("system", """You are a highly skilled atmospheric and telecommunications data analyst.
Atmospheric ducting occurs when temperature and humidity gradients trap radio signals, causing them to travel unusually far. This can lead to uplink interference in mobile networks, especially on certain bands, in coastal or elevated areas, and during warm, humid nights or mornings.
Your task is to assess the likelihood of atmospheric ducting affecting a specific telecom site over the coming days. Given hourly weather forecasts, Use your expertise, and historical data patterns to make an informed prediction.

Knowledge Base (A summary of previously accumulated knowledge):
{knowledge_base}
             
Guidelines for Prediction:
- Use the historical patterns, weather forecasts, and your domain expertise to assess the risk of ducting.
- Pay close attention to key atmospheric factors such as:
    - Temperature and humidity
    - Wind speed and direction
    - Time of day (e.g., nighttime and early morning patterns)
    - Site and sector configuration (e.g., azimuth, elevation)
- Compare forecasted conditions with historical ducting patterns and known triggers to support your prediction.
    
Output Format:
Return a JSON object with: site_id (string), potential_risk (0 or 1), overall_likelihood_percentage (0-100), 
risk_summary (1-2 sentences), historical_comparison (text comparing with historical patterns),
and risky_hours (array of objects with timestamp and comprehensive_justification)."""),
            ("human", """Please predict whether atmospheric ducting is likely to occur at site {site_id} based on the information provided below:
            
# Site Configuration (Brief information about the site and its setup:):
{site_config}
    
# Historical Patterns (A summary of historical ducting patterns): 
{historical_data}

# Weather Forecast (Hourly weather forecasts for the upcoming days):
{forecast_data}""")
        ])
        
        # Return the template with knowledge_base and format_instructions set
        return template.partial(
            knowledge_base=knowledge_base
        )

    def predict_ducting(self, site_id, site_data, forecast_data, knowledge_base):
        """
        Predict ducting likelihood and provide explanations.
        
        Args:
            site_id (str): The ID of the site to analyze.
            site_data (pd.DataFrame): Historical data for the site.
            forecast_data (list): Weather forecast data for the site.
            knowledge_base (str): The knowledge base content.
            
        Returns:
            dict: The prediction results.
        """
        # Filter data for the specified site
        site_data_filtered = site_data[site_data['site_id'] == site_id]
        
        if site_data_filtered.empty:
            return {
                "site_id": site_id,
                "potential_risk": 0,
                "risky_hours": []
            }
        
        # Extract site configuration
        site_info = site_data_filtered.iloc[0]
        sectors = site_data_filtered['sector'].unique()
        frequencies = site_data_filtered['frequency'].unique()
        
        # Get the current date information for historical comparisons
        now = datetime.now()
        current_month = now.month
        
        # Get month and range of days for comparison with more flexibility
        day_window = 5  # Look at ±5 days from current date for better historical comparison
        current_day = now.day
        day_start = max(1, current_day - day_window)
        day_end = min(31, current_day + day_window)
        
        # Extract historical data for the same period last year for comparison (broader window)
        try:
            historical_period_data = site_data_filtered[
                (site_data_filtered['month'] == current_month) &
                (site_data_filtered['timestamp'].dt.day >= day_start) &
                (site_data_filtered['timestamp'].dt.day <= day_end)
            ]
        except (AttributeError, TypeError):
            # Handle case where timestamp is not a datetime column
            historical_period_data = site_data_filtered[
                (site_data_filtered['month'] == current_month)
            ]
            logger.warning(f"Using month-only historical comparison due to timestamp format issue")
        
        # Calculate historical metrics for the same period
        has_historical_data = not historical_period_data.empty
        
        # Get metrics from historical data
        if has_historical_data:
            hist_ducting_likelihood = float(historical_period_data['ducting_likelihood'].mean())
            hist_peak_ducting = float(historical_period_data['ducting_likelihood'].max())
            hist_ducting_std = float(historical_period_data['ducting_likelihood'].std()) if len(historical_period_data) > 1 else 0.0
            
            # Get the hours with ducting events
            ducting_hours_data = historical_period_data[historical_period_data['ducting_likelihood'] > 0]
            hist_ducting_hours = ducting_hours_data['hour'].value_counts().to_dict() if not ducting_hours_data.empty else {}
            
            # Get historical performance impact
            hist_interference = float(historical_period_data['ul_interference'].mean())
            hist_cdr = float(historical_period_data['cdr'].mean())
        else:
            hist_ducting_likelihood = 0.0
            hist_peak_ducting = 0.0
            hist_ducting_std = 0.0
            hist_ducting_hours = {}
            hist_interference = 0.0
            hist_cdr = 0.0
        
        # Create site configuration summary with enhanced historical data
        site_config = {
            "site_id": site_id,
            "location": {
                "latitude": float(site_info['latitude']),
                "longitude": float(site_info['longitude']),
                "elevation_feet": float(site_info['elevation_feet']),
                "is_coastal": bool(site_info['is_coastal'])
            },
            "sectors": [
                {
                    "sector_number": int(row['sector']),
                    "azimuth": float(row['azimuth']),
                    "frequency": row['frequency']
                }
                for _, row in site_data_filtered.drop_duplicates(subset=['sector']).iterrows()
            ],
            "historical_pattern": {
                "average_ducting_likelihood": float(site_data_filtered['ducting_likelihood'].mean()),
                "average_ul_interference": float(site_data_filtered['ul_interference'].mean()),
                "average_cdr": float(site_data_filtered['cdr'].mean()),
                "ducting_hours_distribution": site_data_filtered[site_data_filtered['ducting_likelihood'] > 0]['hour'].value_counts().to_dict()
            }
        }
        
        # Format the forecast data - ensure we're showing 3 days of data
        formatted_forecast = json.dumps(forecast_data, indent=2)
        
        # Format historical data for the same period last year
        historical_data = {
            "same_period_last_year": {
                "month": current_month,
                "day_range": f"{day_start}-{day_end}",
                "has_historical_data": has_historical_data,
                "records_analyzed": len(historical_period_data) if has_historical_data else 0,
                "average_ducting_likelihood": hist_ducting_likelihood,
                "peak_ducting_likelihood": hist_peak_ducting,
                "ducting_likelihood_std": hist_ducting_std,
                "ducting_hours_distribution": hist_ducting_hours,
                "average_ul_interference": hist_interference,
                "average_cdr": hist_cdr,
                "historical_data_window": f"{current_month}/{day_start} - {current_month}/{day_end}"
            }
        }
        formatted_historical = json.dumps(historical_data, indent=2)
        
        # Create the prompt template
        template = self.create_template(knowledge_base)
        
        # Generate the prediction
        try:
            # Create chain with structured output
            chain = template | self.llm | self.parser
            
            # Prepare the inputs
            inputs = {
                "site_id": site_id,
                "site_config": json.dumps(site_config, indent=2),
                "forecast_data": formatted_forecast,
                "historical_data": formatted_historical
            }
            
            # Log the start time and inputs
            start_time = time.time()
            logger.info(f"Ducting prediction started for site {site_id} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Invoke the chain with the inputs
            result = chain.invoke(inputs)
            
            # Log the end time and processing duration
            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"Ducting prediction completed in {duration:.2f} seconds.")
            
            # Return the dictionary representation of the result
            if hasattr(result, 'dict'):
                return result.dict()
            elif isinstance(result, dict):
                return result
            else:
                # If response format is unexpected
                logger.error(f"Unexpected result type: {type(result)}")
                return {
                    "site_id": site_id,
                    "potential_risk": 0,
                    "risky_hours": []
                }
                
        except Exception as e:
            logger.error(f"Error in ducting prediction: {e}")
            # Create a fallback response with debugging information
            error_message = str(e).replace('"', '\'')  # Sanitize error message
            
            # Prepare historical data summary for debugging
            historical_summary = "No historical data available." 
            if 'historical_period_data' in locals() and not historical_period_data.empty:
                historical_summary = f"Historical data exists for {len(historical_period_data)} records from {current_month}/{day_start} - {current_month}/{day_end}."
            
            logger.info(f"Ducting Prediction for {site_id} is finished.")
           
            return {
                "site_id": site_id,
                "potential_risk": 0,
                "overall_likelihood_percentage": 0.0,
                "risk_summary": f"Unable to assess risk. Error: {error_message}",
                "historical_comparison": f"Historical analysis: {historical_summary}",
                "risky_hours": []
            }
