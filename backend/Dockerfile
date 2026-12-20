FROM python:3.11-slim

# Prevent Python from writing pyc files to disc & buffering stdout/stderr
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    U2NET_HOME=/code/.u2net

# --- System dependencies for Pillow, NumPy, SciPy, rembg, ONNXRuntime ---
# libgl1-mesa-dri is required for headless OpenGL context in Pillow;
# libglib2.0-0 and libgomp1 are required by ONNX Runtime and NumPy/SciPy.
# build-essential is required for compiling some Python packages.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        curl \
        libgl1-mesa-dri \
        libglib2.0-0 \
        libgomp1 \
        && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# --- Install Python dependencies with layer caching ---
# Copy requirements first to leverage Docker build cache
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --- Pre-download rembg models at build time ---
# This ensures instant startup and inference (no network delay at runtime)
RUN mkdir -p /code/.u2net && \
    python -c "from rembg import new_session; new_session('isnet-general-use'); new_session('u2net')"

# --- Create directories ---
RUN mkdir -p /code/static/outputs

# --- Copy project files ---
# Backend source code (build context is backend/)
COPY app /code/app
COPY start.sh /code/start.sh

# --- Expose the default port ---
# Render dynamically assigns port at runtime; 10000 is the fallback
EXPOSE 10000

# --- Start the application ---
# Use start.sh which reads $PORT from environment (Render provides it)
# Falls back to 10000 when running locally without PORT set
CMD ["sh", "/code/start.sh"]
