from datetime import datetime
import re

######################### Constants #########################

## Mapping Direction String to direction degrees
DIRECTION_DEGREES = {
        "N": 0.0,
        "NNE": 22.5,
        "NE": 45.0,
        "ENE": 67.5,
        "E": 90.0,
        "ESE": 112.5,
        "SE": 135.0,
        "SSE": 157.5,
        "S": 180.0,
        "SSW": 202.5,
        "SW": 225.0,
        "WSW": 247.5,
        "W": 270.0,
        "WNW": 292.5,
        "NW": 315.0,
        "NNW": 337.5
    }

## URLs for scraping
forecasts_urls = {
    "cairo" : [
        "https://www.accuweather.com/en/eg/cairo/127164/hourly-weather-forecast/127164?day=1",
        "https://www.accuweather.com/en/eg/cairo/127164/hourly-weather-forecast/127164?day=2",
        "https://www.accuweather.com/en/eg/cairo/127164/hourly-weather-forecast/127164?day=3"
    ],
    "alex" : [
        "https://www.accuweather.com/en/eg/alexandria/126995/hourly-weather-forecast/126995?day=1",
        "https://www.accuweather.com/en/eg/alexandria/126995/hourly-weather-forecast/126995?day=2",
        "https://www.accuweather.com/en/eg/alexandria/126995/hourly-weather-forecast/126995?day=3"
    ],
    "suez" : [
        "https://www.accuweather.com/en/eg/suez/127330/hourly-weather-forecast/127330?day=1",
        "https://www.accuweather.com/en/eg/suez/127330/hourly-weather-forecast/127330?day=2",
        "https://www.accuweather.com/en/eg/suez/127330/hourly-weather-forecast/127330?day=3",
    ],
    "aswan" : [
        "https://www.accuweather.com/en/eg/aswan/1-127358_1_al/hourly-weather-forecast/1-127358_1_al?day=1",
        "https://www.accuweather.com/en/eg/aswan/1-127358_1_al/hourly-weather-forecast/1-127358_1_al?day=2",
        "https://www.accuweather.com/en/eg/aswan/1-127358_1_al/hourly-weather-forecast/1-127358_1_al?day=3",
    ],
    "sharm" : [
        "https://www.accuweather.com/en/eg/ofira/128448/hourly-weather-forecast/128448?day=1",
        "https://www.accuweather.com/en/eg/ofira/128448/hourly-weather-forecast/128448?day=2",
        "https://www.accuweather.com/en/eg/ofira/128448/hourly-weather-forecast/128448?day=3",
    ]
}

########### Processing Accurate Weather Site Data ###########
def process_accu_hours(hour_str):
    dt = datetime.strptime(hour_str.strip(), "%I %p")
    return dt.hour

def process_accu_temperature(temp_str):
    match = re.search(r'\d+', temp_str)
    return int(match.group()) if match else None

def process_accu_humidity(humidity_str):
    match = re.search(r'\d+', humidity_str)
    return int(match.group()) if match else None

def process_accu_wind(wind_str):

    match = re.match(r'([A-Z]{1,3})\s+(\d+)', wind_str.strip())
    if not match:
        return None, None
    
    direction_str, speed_str = match.groups()
    wind_speed = int(speed_str)
    direction_deg = DIRECTION_DEGREES.get(direction_str.upper(), None)
    
    return wind_speed, direction_deg
##############################################################