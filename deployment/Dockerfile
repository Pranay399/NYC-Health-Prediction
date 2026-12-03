# NYC Street Tree Health Prediction — FastAPI + MLflow Serving Container
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_DB_PATH=/app/mlflow/mlflow.db \
    FEATURE_TRANSFORMER_PATH=/app/data/processed/feature_transformer.joblib \
    MODEL_METADATA_PATH=/app/models/model_metadata.json \
    MLFLOW_REGISTERED_MODEL=nyc-street-tree-health-xgb \
    MLFLOW_MODEL_ALIAS=champion

WORKDIR /app

# Install OpenMP runtime required by XGBoost wheels on Debian slim
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*

COPY deployment/requirements.txt /app/deployment/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/deployment/requirements.txt

# Copy serving code, shared preprocessing/feature modules, and persisted metadata
# (.dockerignore excludes large CSVs/local MLflow DBs; mount feature_transformer.joblib
# and mlflow/mlflow.db + mlflow/mlartifacts at runtime when building in clean CI)
COPY src /app/src
COPY mlflow /app/mlflow
COPY deployment /app/deployment
COPY models/model_metadata.json /app/models/model_metadata.json
COPY data/processed/ /app/data/processed/

# Ensure runtime artifact directories exist for volume mounts and set non-root user
RUN mkdir -p /app/data/processed /app/mlflow/mlartifacts && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
