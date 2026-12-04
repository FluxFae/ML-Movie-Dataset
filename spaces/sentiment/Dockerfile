FROM python:3.11-slim

WORKDIR /app

COPY spaces/sentiment/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
ENV PYTHONPATH=/app/src
ENV SENTIMENT_MODEL_DIR=/app/model
ENV SENTIMENT_METRICS_PATH=/app/sentiment_metrics.json

EXPOSE 7860

CMD ["uvicorn", "ml_movie_data.sentiment.app:app", "--host", "0.0.0.0", "--port", "7860"]
