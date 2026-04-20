from bs4 import BeautifulSoup

from datetime import datetime, timedelta
import time
import os
import json
import logging

logger = logging.getLogger(__name__)

from src.utils.forcast_utils import (
    process_accu_hours,
    process_accu_temperature,
    process_accu_humidity,
    process_accu_wind,
    forecasts_urls
)
from paths import Paths


def _scrape_with_selenium(url, timeout=60):
    """Primary method: scrape using Selenium + Firefox (local/Docker environments)."""
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    # Firefox options setup
    options = webdriver.FirefoxOptions()

    # Handle reliability and performance
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-infobars")
    options.add_argument("--disable-extensions")
    options.add_argument("--start-maximized")
    options.add_argument("--window-size=1920,1080")
    options.set_preference("dom.webdriver.enabled", False)  # Disable WebDriver detection

    html = None
    driver = webdriver.Firefox(options=options)

    try:
        driver.set_page_load_timeout(timeout)

        print("[INFO] Loading page...")
        driver.get(url)

        # Wait for full page ready state
        WebDriverWait(driver, timeout).until(
            lambda d: d.execute_script("return document.readyState") == "complete"
        )

        print("[INFO] Waiting for key content...")
        WebDriverWait(driver, timeout).until(
            EC.any_of(
                EC.presence_of_element_located((By.CSS_SELECTOR, ".current-weather")),
                EC.presence_of_element_located((By.CSS_SELECTOR, ".forecast-container")),
                EC.presence_of_element_located((By.TAG_NAME, "body"))
            )
        )

        time.sleep(2)  # Optional buffer
        html = driver.page_source
        print("[SUCCESS] Content retrieved via Selenium.")

    except Exception as e:
        print(f"[ERROR] Selenium scraping failed: {e}")

    finally:
        if driver:
            try:
                driver.quit()
                print("[INFO] Browser closed.")
            except Exception as ex:
                print(f"[WARN] Browser already closed: {ex}")

    return html


def _scrape_with_cloudscraper(url, timeout=60):
    """Fallback method: scrape using cloudscraper (cloud environments without a browser)."""
    import cloudscraper

    html = None
    scraper = cloudscraper.create_scraper(
        browser={
            'browser': 'firefox',
            'platform': 'windows',
            'mobile': False
        }
    )

    try:
        print("[INFO] Fetching page via cloudscraper...")
        response = scraper.get(url, timeout=timeout)
        response.raise_for_status()
        html = response.text
        print("[SUCCESS] Content retrieved via cloudscraper.")
    except Exception as e:
        print(f"[ERROR] Cloudscraper fetch failed: {e}")

    return html


def scrape_accu_weather(url, timeout=60):
    """Scrape AccuWeather: try Selenium/Firefox first, fall back to cloudscraper."""
    logger.info(f"Scraping URL: {url}")
    scraping_time = datetime.now()
    html = None
    method_used = None

    # Primary: try Selenium + Firefox
    try:
        html = _scrape_with_selenium(url, timeout)
        if html:
            method_used = "Selenium/Firefox"
    except Exception as e:
        logger.warning(f"Selenium not available ({e}), falling back to cloudscraper...")

    # Fallback: use cloudscraper if Selenium failed or is unavailable
    if html is None:
        try:
            html = _scrape_with_cloudscraper(url, timeout)
            if html:
                method_used = "cloudscraper"
        except Exception as e:
            logger.error(f"Cloudscraper fallback also failed: {e}")

    # Log result summary
    if html:
        has_hourly_data = "hourly-wrapper" in html
        logger.info(f"Scraping succeeded using [{method_used}] | HTML length: {len(html)} chars | Contains hourly data: {has_hourly_data}")
        if not has_hourly_data:
            logger.warning(f"HTML retrieved but does NOT contain expected 'hourly-wrapper' div. The page may not have rendered forecast data.")
            logger.debug(f"First 500 chars of HTML: {html[:500]}")
    else:
        logger.error(f"Both scraping methods failed for URL: {url}")

    return html, scraping_time


def parse_accu_html(html_content):

    try:
        soup = BeautifulSoup(html_content, "html.parser")
    except Exception as ex:
        logger.error(f"Failed to parse page html content: {ex}")
        return []

    cards_div = soup.find("div", {"class" : "hourly-wrapper content-module"})

    if cards_div:
        card_divs = cards_div.find_all("div", {"class" : "accordion-item hour"})

        if card_divs:
            cards_data = []
            for card_div in card_divs:
                card_data = {}
                top_div = card_div.find("div", {"class" : "hourly-card-top"})
                if top_div:
                    sub_top_div = top_div.find("div", {"class" : "hourly-card-subcontaint"})
                    if sub_top_div:
                        hour_el = sub_top_div.find("h2", {"class" : "date"})
                        temp_el = sub_top_div.find("div", {"class" : "temp metric"}) or sub_top_div.find("div", {"class" : "temp"})
                        if hour_el:
                            card_data["Hour"] = hour_el.text.strip()
                        if temp_el:
                            card_data["Temperature"] = temp_el.text.strip()
                weather_details_div = card_div.find("div", {"class" : "panel no-realfeel-phrase"})
                if weather_details_div:
                    paragraphs = weather_details_div.find_all("p")
                    if paragraphs:
                        for p in paragraphs:
                            if p.contents:
                                key = p.contents[0].strip()
                                value_el = p.find('span', {"class" : "value"})
                                if value_el:
                                    card_data[key] = value_el.text
                weather_details_div_2 = card_div.find("div", {"class" : "accordion-item-content"})
                if weather_details_div_2:
                    weather_details_div_sub = weather_details_div_2.find("div", {"class" : "panel no-realfeel-phrase"})
                    if weather_details_div_sub:
                        paragraphs = weather_details_div_sub.find_all("p")
                        if paragraphs:
                            for p in paragraphs:
                                if p.contents:
                                    key = p.contents[0].strip()
                                    value_el = p.find('span', {"class" : "value"})
                                    if value_el:
                                        card_data[key] = value_el.text
                if card_data:
                    cards_data.append(card_data)
                else:
                    logger.debug(f"Skipping empty card: {card_div.get_text(strip=True)[:100]}")
            return cards_data
        else:
            logger.warning("No 'accordion-item hour' divs found inside hourly-wrapper")
            return []
    else:
        logger.warning("No 'hourly-wrapper content-module' div found in HTML")
        return []
    

def process_accu_output(forecasts, scraping_time, day_num):
    
    base_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    base_date += timedelta(days=day_num)
    if scraping_time.hour >= 23:
        base_date += timedelta(days=1)

    processed_forecasts = []
    for forecast in forecasts:

        timestamp = base_date + timedelta(hours=process_accu_hours(forecast["Hour"]))
        temperature = process_accu_temperature(forecast["Temperature"])
        humidity = process_accu_humidity(forecast["Humidity"])
        wind_speed, wind_direction = process_accu_wind(forecast["Wind"])

        results = {
            "timestamp" : timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            "temperature_c" : temperature,
            "humidity_percent" : humidity,
            "wind_speed_kmph" : wind_speed,
            "wind_direction_deg" : wind_direction
        }

        # Validating results - check for nulls
        for k, v in results.items():
            if v is None:
                if len(processed_forecasts) != 0:
                    # replace null value with nearest value
                    results[k] = processed_forecasts[-1][k]
                else:
                    # replace null value with 0
                    results[k] = 0
        processed_forecasts.append(results)

    return processed_forecasts


def get_forecasts():
    try:
        logger.info("========== Starting forecast collection ==========")
        results = {}
        for city, urls in forecasts_urls.items():
            results[city] = []
            logger.info(f"--- Processing city: {city} ({len(urls)} day(s)) ---")
            for day_num, url in enumerate(urls):
                html_content, scraping_time = scrape_accu_weather(url)
                if html_content is None:
                    logger.warning(f"Skipping {city} day {day_num} — scraping returned no content")
                    continue
                forecasts = parse_accu_html(html_content)
                logger.info(f"{city} day {day_num}: parsed {len(forecasts)} hourly forecasts from HTML")
                if forecasts:
                    logger.info(f"{city} day {day_num} sample (first record): {json.dumps(forecasts[0], indent=2)}")
                else:
                    logger.warning(f"{city} day {day_num}: parsed 0 forecasts — HTML may not contain expected data")
                outputs = process_accu_output(forecasts, scraping_time, day_num)
                if outputs:
                    logger.info(f"{city} day {day_num} processed sample (first record): {json.dumps(outputs[0], indent=2)}")
                results[city].append(outputs)

        # Final summary
        total_records = sum(len(day) for city_data in results.values() for day in city_data)
        logger.info(f"========== Forecast collection complete: {len(results)} city/cities, {total_records} total records ==========")

        if not any(results.values()):
            logger.error("No forecast data could be scraped from any city")
            return None

        with open(os.path.join(Paths.FORECASTS_OUTPUTS_DIR, Paths.FORECASTS_FILE_NAME), "w") as output_file:
            json.dump(results, output_file, indent=4)
        logger.info(f"Forecasts saved to {os.path.join(Paths.FORECASTS_OUTPUTS_DIR, Paths.FORECASTS_FILE_NAME)}")

        return results
    except Exception as e:
        logger.error(f"Forecasting failed: {e}", exc_info=True)
        return None