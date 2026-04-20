from src.weather_forecast.get_accu_forecasts import get_forecasts
from src.remediation.recommend import get_recommendations
from paths import Paths

import pandas as pd
import os
import json
from src.kafka_utils.kafka_client import kafka_producer
from configs import KafkaConfigs
import logging

logger = logging.getLogger(__name__)

def run_job():
    forecasts = get_forecasts()

    data_df = pd.read_csv(os.path.join(Paths.DATA_DIR, "sites_env_threats.csv"), parse_dates=["timestamp"])

    recommendations_msg = get_recommendations(data=data_df, forecasts=forecasts)

    logger.info(f"Sending message to topic: {KafkaConfigs.KAFKA_PRODUCER_TOPIC}")
    
    kafka_producer(KafkaConfigs.KAFKA_PRODUCER_TOPIC, message=recommendations_msg)
    
    logger.info(f"Message sent to topic: {KafkaConfigs.KAFKA_PRODUCER_TOPIC}")

    return
