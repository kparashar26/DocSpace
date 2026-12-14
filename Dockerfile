
# Use Python 3.13 to match the existing DocSpace environment.
FROM python:3.13-slim

# Keep Python output visible in Docker logs.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the application working directory.
WORKDIR /app

# Install Tesseract because document processing uses OCR.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definitions first for Docker layer caching.
COPY requirements.txt .

# Install API, Celery and document-processing dependencies.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install Gunicorn and its Uvicorn worker for the API container.
RUN pip install --no-cache-dir gunicorn uvicorn-worker

# Copy the complete application, including the Celery worker.
COPY app/ ./app/

# Copy Gunicorn configuration for the API container.
COPY gunicorn.conf.py .

# API port. The worker does not expose an HTTP port.
EXPOSE 8000

# Default command starts the API.
# Docker Compose overrides this command for the worker container.
CMD ["gunicorn", "app.main:app", "--config", "gunicorn.conf.py"]
