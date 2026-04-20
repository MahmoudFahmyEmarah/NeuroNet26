import os
import json
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from paths import Paths

# Load environment variables
load_dotenv()

def generate_column_descriptions(llm_model="openai"):
    """
    Generate detailed descriptions of columns in the dataset using LLM.
    
    Args:
        llm_model (str): The LLM model to use ('openai' or 'gemini').
        
    Returns:
        dict: Column names and their descriptions.
    """
    descriptions_file = os.path.join(Paths.OUTPUTS_DIR, Paths.DATA_COL_DESC_FILE)
    
    # Check if descriptions file already exists
    if os.path.exists(descriptions_file):
        with open(descriptions_file, 'r') as f:
            return json.load(f)
    
    # Initialize LLM
    if llm_model == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found in environment variables")
        
        llm = ChatOpenAI(
            model="gpt-4.1",
            temperature=0.2,
            api_key=api_key
        )
    elif llm_model == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API key not found in environment variables")
        
        genai.configure(api_key=api_key)
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.2,
            google_api_key=api_key
        )
    else:
        raise ValueError(f"Unsupported LLM model: {llm_model}")
    
    # List of columns in the dataset
    columns = [
        "timestamp",
        "site_id",
        "is_coastal",
        "sector",
        "frequency",
        "month",
        "hour",
        "latitude",
        "longitude",
        "elevation_feet",
        "azimuth",
        "temperature_c",
        "humidity_percent",
        "wind_speed_mps",
        "wind_direction_deg",
        "ducting_likelihood",
        "ul_interference",
        "cdr"
    ]
    
    # Create prompt template
    template = """
    You are an expert in telecommunications and atmospheric physics. Please provide a detailed, scientific description
    of the following column in a telecom network dataset focused on atmospheric ducting effects:
    
    Column name: {column_name}
    
    This is for a project analyzing how atmospheric ducting affects cell tower performance and call drop rates (CDR).
    Provide 2-3 sentences that explain what the column represents, its importance, and how it relates to ducting phenomena.
    
    Respond with only the description, no additional text.
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Generate descriptions
    descriptions = {}
    for column in columns:
        try:
            chain = prompt | llm
            response = chain.invoke({"column_name": column})
            
            # Extract content based on model type
            if llm_model == "openai":
                description = response.content
            else:
                description = response.text
                
            descriptions[column] = description.strip()
        except Exception as e:
            print(f"Error generating description for {column}: {e}")
            descriptions[column] = f"Column representing {column.replace('_', ' ')}."
    
    # Save descriptions
    # os.makedirs(os.path.join("src", "data"), exist_ok=True)
    with open(descriptions_file, 'w') as f:
        json.dump(descriptions, f, indent=4)
    
    return descriptions
