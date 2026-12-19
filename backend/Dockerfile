FROM python:3.11-slim

# Prevent Python from writing pyc files to disc & buffering stdout/stderr
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    U2NET_HOME=/code/.u2net

# Install system dependencies required for OpenCV, Pillow, and ONNXRuntime
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download rembg models so startup and inference are instant
RUN mkdir -p /code/.u2net && \
    python -c "from rembg import new_session; new_session('isnet-general-use'); new_session('u2net')"

# Create directory for static outputs
RUN mkdir -p /code/static/outputs

# Copy project files
COPY . /code

# Expose port 7860 for Hugging Face Spaces
EXPOSE 7860

# Run FastAPI app with uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
