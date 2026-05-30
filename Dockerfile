FROM python:3.11-slim

# System dependencies for lxml, openpyxl
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libxml2-dev \
        libxslt-dev \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create data directories
RUN mkdir -p data/raw/m1 data/raw/m2 data/raw/m3 data/raw/m4 data/raw/m5 data/processed

# Streamlit config
RUN mkdir -p /root/.streamlit
COPY .streamlit/config.toml /root/.streamlit/config.toml

EXPOSE 8501

# Entrypoint: real data + synthetic fallback by default.
# Set DEMO_MODE=1 in environment for fully offline/demo mode (no HTTP requests).
CMD ["bash", "-c", "if [ \"$DEMO_MODE\" = \"1\" ]; then python pipeline.py --demo; else python pipeline.py; fi && streamlit run dashboard/app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true"]
