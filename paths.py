from pathlib import Path
import os

class Paths:
    # Root of the project
    ROOT = Path(__file__).parent.resolve()
    DATA_DIR = os.path.join(ROOT, 'data')
    RESOURCES_DIR = os.path.join(ROOT, 'resources')
    KB_RESOURCES_DIR = os.path.join(ROOT, 'resources', 'knowledge_base')
    OUTPUTS_DIR = os.path.join(ROOT, 'outputs')
    FORECASTS_OUTPUTS_DIR = os.path.join(ROOT, 'outputs', 'forecasts')
    ASSETS_DIR = os.path.join(ROOT, 'assets')
    RECOMMENDATIONS_OUTPUTS_DIR = os.path.join(ROOT, 'outputs', 'recommendations')
    DATA_FILE_NAME = "sites_env_threats.csv"
    KB_FILE_NAME = "4G_Performance_KnowledgeBase.md"
    FORECASTS_FILE_NAME = "accu_weather_forecasts.json"
    DATA_COL_DESC_FILE = "column_descriptions.json"