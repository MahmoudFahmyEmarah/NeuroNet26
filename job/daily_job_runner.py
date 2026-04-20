import schedule
import time
from daily_job import run_job
import logging

# Explicit logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("/tmf-neuronets-app/logs/dailyjob.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def scheduled_job():
    logger.info("Running scheduled job...")
    try:
        run_job()
    except Exception as e:
        logger.exception(f"Error occurred during scheduled job. {e}")

schedule.every().day.at("01:00").do(scheduled_job)   ## UTC

if __name__ == "__main__":
    while True:
        schedule.run_pending()
        time.sleep(10)