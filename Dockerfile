# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    streamlit \
    requests \
    numpy \
    pandas \
    scikit-learn \
    mlflow \
    prefect \
    pytest

COPY src/ ./src/
COPY flows/ ./flows/
COPY tests/ ./tests/
COPY reports/ ./reports/

EXPOSE 8000 8501

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
