
# Use Python 3.13 to match the existing DocSpace environment.
FROM python:3.13-slim

# Keep Python output visible in Docker logs.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the application working directory.
WORKDIR /app

# Install Tesseract because DocSpace uses OCR for embedded images
# inside supported PDF and DOCX documents.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definitions first to improve Docker build caching.
COPY requirements.txt .

# Install the existing API dependencies.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install Gunicorn and its Uvicorn worker separately.
RUN pip install --no-cache-dir gunicorn uvicorn-worker

# Copy the application source code.
COPY app/ ./app/

# Gunicorn configuration will be created separately.
COPY gunicorn.conf.py .

# Expose the FastAPI application port.
EXPOSE 8000

# Start the API using Gunicorn.
# The worker count and worker class will be configured in gunicorn.conf.py.
CMD ["gunicorn", "app.main:app", "--config", "gunicorn.conf.py"]
