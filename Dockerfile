FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

# deps first for layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# app code + config + the deployed strategy selection
COPY tradewind ./tradewind
COPY config.yaml ./config.yaml
COPY reports ./reports

# data/ (SQLite DB + candle cache) is a mounted volume at runtime
RUN mkdir -p data runs

EXPOSE 8000
# default = the signal publisher; the web service overrides command in compose
CMD ["python", "-m", "tradewind", "signal"]
