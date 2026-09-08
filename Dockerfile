# Runs the Streamlit interface. Assumes a model has already been trained and
# promoted; mount mlflow.db and mlartifacts at run time.
#
#   docker build -t income-predictor .
#   docker run -p 8501:8501 --env-file .env \
#     -v "$(pwd)/mlflow.db:/app/mlflow.db" \
#     -v "$(pwd)/mlartifacts:/app/mlartifacts" \
#     income-predictor

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8501/_stcore/health').status_code==200 else 1)"

CMD ["streamlit", "run", "src/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true"]
