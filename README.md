# NeuroNet: Environmental Threat Impact Prediction

NeuroNet is an advanced analytics and prediction system designed to identify potential environmental threats to network infrastructure before they cause service disruptions.

## Features

- **Exploratory Data Analysis (EDA)**: Interactive visualizations of weather data and network performance metrics.
- **Time Series Analysis**: Seasonal decomposition and anomaly detection for environmental patterns.
- **Risk Prediction**: ML-powered prediction of network infrastructure risks based on environmental factors.
- **AI Recommendations**: AI-powered mitigation strategies to protect network assets.

## Getting Started

### Prerequisites
- Docker installed on your machine.
- Access to a Kafka cluster.
- OpenAI API key (for AI recommendation and predictions)
- Gemini API key (for AI recommendation and predictions)
The API keys should be provided inside a .env file inside the container.

## Usage
1. Build the Docker Image

```bash
docker build -t neuronet-app .
```

2. Run the Container
```bash
docker run -p 8501:8501 --name neuronet-container neuronet-app
```
The container will automatically:
- Start the Streamlit web application on port 8501.
- Launch the daily job script that generates JSON and pushes it to Kafka.

## License

This project is licensed for internal use only.