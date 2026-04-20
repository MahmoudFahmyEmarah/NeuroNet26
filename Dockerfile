# Use official Python 3.11 image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    gnupg2 \
    curl \
    unzip \
    firefox-esr \
    ca-certificates \
    libgtk-3-0 \
    libdbus-glib-1-2 \
    libnss3 \
    libxss1 \
    libasound2 \
    libxt6 \
    libxrandr2 \
    libgl1 \
    libglib2.0-0 \
    supervisor \
    && rm -rf /var/lib/apt/lists/*

# Install Geckodriver
ENV GECKODRIVER_VERSION=0.34.0
RUN wget -q "https://github.com/mozilla/geckodriver/releases/download/v${GECKODRIVER_VERSION}/geckodriver-v${GECKODRIVER_VERSION}-linux64.tar.gz" \
    && tar -xzf "geckodriver-v${GECKODRIVER_VERSION}-linux64.tar.gz" -C /usr/local/bin \
    && rm "geckodriver-v${GECKODRIVER_VERSION}-linux64.tar.gz"

# Create app directory and set working dir
WORKDIR /tmf-neuronets-app

ENV PYTHONPATH=/tmf-neuronets-app

# Copy supervisor config
COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy Streamlit config first to ensure it's available
COPY .streamlit /tmf-neuronets-app/.streamlit

# Copy rest of the app
COPY . .

# Create logs directory with correct permissions
RUN mkdir -p /tmf-neuronets-app/logs

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["/usr/bin/supervisord"]
# ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]