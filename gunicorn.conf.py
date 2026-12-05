
# Bind Gunicorn to all network interfaces inside the Docker container.
bind = "0.0.0.0:8000"

# Run four independent API worker processes.
workers = 4

# Use Uvicorn's ASGI worker implementation for FastAPI.
worker_class = "uvicorn_worker.UvicornWorker"

# Allow long-running requests, especially document processing and RAG.
timeout = 600

# Give workers time to finish active requests during shutdown.
graceful_timeout = 30

# Keep connections alive briefly for efficient HTTP communication.
keepalive = 5

# Do not preload the application before workers are forked.
# This avoids sharing initialized resources between processes.
preload_app = False

# Send access logs and application errors to Docker's log collector.
accesslog = "-"
errorlog = "-"

# Use informational logging for deployment diagnostics.
loglevel = "info"
