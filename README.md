# NeuroNet: Environmental Threat Impact Prediction

NeuroNet is an advanced analytics and prediction system designed to identify potential environmental threats to network infrastructure before they cause service disruptions.

## Features

- **Exploratory Data Analysis (EDA)**: Interactive visualizations of weather data and network performance metrics.
- **Time Series Analysis**: Seasonal decomposition and anomaly detection for environmental patterns.
- **Risk Prediction**: ML-powered prediction of network infrastructure risks based on environmental factors.
- **AI Recommendations**: AI-powered mitigation strategies to protect network assets.

---

## Running Locally on Windows

### 1. Check Python Installation

Open a terminal (PowerShell or Command Prompt) and run:

```bash
python --version
```

You should see Python **3.11.x**. If Python is not installed, download it from [python.org](https://www.python.org/downloads/) and make sure to check **"Add Python to PATH"** during installation.

### 2. Check pip Installation

```bash
pip --version
```

If pip is not recognized, run:

```bash
python -m ensurepip --upgrade
```

### 3. Clone the Repository

```bash
git clone https://github.com/MahmoudFahmyEmarah/NeuroNet26.git
cd NeuroNet26
```

### 4. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Set Up Environment Variables

Create a `.env` file in the project root (use `.env.exapmple` as a reference):

```bash
copy .env.exapmple .env
```

Then open `.env` and fill in your API keys:

```
OPENAI_API_KEY=your-openai-api-key-here
GEMINI_API_KEY=your-gemini-api-key-here
DEBUG=False
ENABLE_CACHING=True
```

### 7. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at [http://localhost:8501](http://localhost:8501).

---

## Running with Docker

### Prerequisites

- Docker installed on your machine.
- Access to a Kafka cluster.

### 1. Build the Docker Image

```bash
docker build -t neuronet-app .
```

### 2. Run the Container

```bash
docker run -p 8501:8501 --name neuronet-container neuronet-app
```

The container will automatically:
- Start the Streamlit web application on port 8501.
- Launch the daily job script that generates JSON and pushes it to Kafka.

---

## Project Structure

```
NeuroNet26/
├── app.py                  # Main Streamlit application
├── configs.py              # Kafka configuration
├── paths.py                # Project path definitions
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker build configuration
├── supervisord.conf        # Process manager config (Docker)
├── .env.exapmple           # Environment variables template
├── data/                   # Input datasets
├── outputs/                # Generated forecasts and recommendations
├── resources/              # Knowledge base files
├── assets/                 # Images and static assets
├── src/
│   ├── agents/             # AI agents (ducting prediction, remediation)
│   ├── kafka_utils/        # Kafka producer/consumer
│   ├── remediation/        # Recommendation engine
│   ├── ui_streamlit/       # Streamlit UI pages
│   ├── ui_utils/           # Visualization and description utilities
│   ├── utils/              # Data processing utilities
│   └── weather_forecast/   # AccuWeather scraping and processing
└── job/                    # Scheduled daily job scripts
```

## License

This project is licensed for internal use only.