import os
import json
import time
from datetime import datetime
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from typing import List, Dict, Optional, Any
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
    def __init__(self, agent_type="remediation"):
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

class RemediationOutput(BaseModel):
    """Schema for remediation recommendation output."""
    site_id: str = Field(description="The ID of the site")
    recommendations: Dict[str, List[str]] = Field(description="Dictionary mapping timestamps to lists of recommendations")
    
    # Add schema method to handle both Pydantic v1 and v2
    @classmethod
    def schema(cls):
        # Backwards compatibility for older versions of pydantic
        if hasattr(cls, "model_json_schema"):
            return cls.model_json_schema()
        return cls.schema_json()

class RemediationAgent:
    """
    Agent for providing remediation recommendations based on ducting forecasts.
    """
    
    def __init__(self, llm_model="openai"):
        """
        Initialize the remediation agent.
        
        Args:
            llm_model (str): The LLM model to use ('openai' or 'gemini').
        """
        self.llm_model = llm_model
        # Create the logging handler for this agent
        self.logging_handler = LLMLoggingHandler(agent_type="remediation")
        self.llm = self._initialize_llm()
        self.parser = PydanticOutputParser(pydantic_object=RemediationOutput)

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
                callbacks=[self.logging_handler]
            )
        else:
            raise ValueError(f"Unsupported LLM model: {self.llm_model}")

    def create_template(self, knowledge_base):
        """
        Create the prompt template for remediation recommendations.
        
        Args:
            knowledge_base (str): The knowledge base content.
            
        Returns:
            ChatPromptTemplate: The prompt template.
        """
        # Create custom format instructions to avoid Pydantic version issues
        format_instructions = """
        The output should be formatted as a JSON instance that conforms to the JSON schema below.

        ```json
        {
            "site_id": "string",
            "recommendations": {
                "timestamp1": ["recommendation1", "recommendation2", "..."],
                "timestamp2": ["recommendation1", "recommendation2", "..."]
            }
        }
        ```
        """
        
        # Build the template using the ChatPromptTemplate.from_messages method
        template = ChatPromptTemplate.from_messages([
            ("system", """You are an AI expert in telecommunications network optimization and remediation strategies for atmospheric ducting effects. 
Your task is to provide precise, actionable recommendations to mitigate the impact of predicted ducting events based on the input ducting forecasts and telecom site configurations.
Your recommendations should be practical, implementable actions that network engineers can take to prevent service degradation.

Knowledge Base (A summary of previously accumulated knowledge):
{knowledge_base}             

Follow these guidelines:
1. Focus on the most effective remediation strategies from the knowledge base.
2. Tailor recommendations to the specific characteristics of the site (frequency bands, sectors, elevation).
3. Provide different recommendations for different timestamps if appropriate.
4. Be specific about which sectors and frequency bands should be adjusted.
5. Include both immediate tactical actions and longer-term strategic recommendations.  
                      
Output format:
Provide specific remediation recommendations for each risky timestamp identified in the forecasts.
{format_instructions}"""),
            ("human", """Please provide remediation recommendations for site {site_id} based on this ducting forecast.

# Site Configuration and Details
{site_config}

# Ducting Forecast Results
{ducting_forecast}""")
        ])
        
        # Return the template with knowledge_base and format_instructions set
        return template.partial(
            knowledge_base=knowledge_base,
            format_instructions=format_instructions
        )

    def get_recommendations(self, site_id, site_data, ducting_forecast, knowledge_base):
        """
        Get remediation recommendations based on ducting forecast.
        
        Args:
            site_id (str): The ID of the site to analyze.
            site_data (pd.DataFrame): Historical data for the site.
            ducting_forecast (dict): Ducting forecast results.
            knowledge_base (str): The knowledge base content.
            
        Returns:
            dict: The remediation recommendations.
        """
        # Check if there is any risk to remediate
        if ducting_forecast.get('potential_risk', 0) == 0 or not ducting_forecast.get('risky_hours', []):
            return {
                "site_id": site_id,
                "recommendations": {}
            }
        
        # Filter data for the specified site
        site_data_filtered = site_data[site_data['site_id'] == site_id]
        
        if site_data_filtered.empty:
            return {
                "site_id": site_id,
                "recommendations": {}
            }
        
        # Extract site configuration
        site_info = site_data_filtered.iloc[0]
        sectors = site_data_filtered['sector'].unique()
        frequencies = site_data_filtered['frequency'].unique()
        
        # Create site configuration summary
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
        
        # Create the prompt template
        template = self.create_template(knowledge_base)
        
        # Generate the recommendations
        try:
            # Create chain with structured output
            chain = template | self.llm | self.parser
            
            # Prepare the inputs
            inputs = {
                "site_id": site_id,
                "site_config": json.dumps(site_config, indent=2),
                "ducting_forecast": json.dumps(ducting_forecast, indent=2)
            }
            
            # Log the start time and inputs
            start_time = time.time()
            logger.info(f"Remediation recommendations started for site {site_id} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Invoke the chain with the inputs
            result = chain.invoke(inputs)
            
            # Log the end time and processing duration
            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"Remediation recommendations completed in {duration:.2f} seconds")
            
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
                    "recommendations": {}
                }
                
        except Exception as e:
            logger.error(f"Error in remediation recommendations: {e}")
            # Return a default response on error
            return {
                "site_id": site_id,
                "recommendations": {}
            }
