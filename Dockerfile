FROM python:3.11-slim

# Install system dependencies needed for OpenCV (used by YOLO/Ultralytics)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces requires the app to run as user 1000, not root
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Copy the requirements file first to take advantage of Docker caching
COPY --chown=user backend/requirements.txt /app/requirements.txt

# Install all Python packages (PyTorch, Ultralytics, FastAPI, etc.)
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything else from the final-web-site folder (.pt models + backend code)
COPY --chown=user . /app

# Change working directory into backend so FastAPI can find templates and static files relative to main.py
WORKDIR /app/backend

# Hugging Face exposes port 7860 to the outside world
EXPOSE 7860

# Start the uvicorn server on host 0.0.0.0 (all interfaces) and port 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
