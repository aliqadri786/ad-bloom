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
# The requirements.txt is at the repo root level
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
# Backend source code (not the entire repo)
COPY backend/app /code/app
COPY backend/ai /code/ai
COPY backend/compose.py /code/compose.py
COPY backend/cutout.py /code/cutout.py
COPY backend/identity.py /code/identity.py
COPY backend/imaging.py /code/imaging.py
COPY backend/llm.py /code/llm.py
COPY backend/offers.py /code/offers.py
COPY backend/preprocess.py /code/preprocess.py
COPY backend/studio_photo.py /code/studio_photo.py
COPY backend/templates.py /code/templates.py
COPY backend/validation.py /code/validation.py
COPY backend/main.py /code/main.py

# --- Environment configuration ---
# Honor Render's PORT environment variable (defaults to 7860)
# The app's main.py reads PORT env var; we set a default in the CMD
ENV PORT=${PORT:-7860}

# --- Expose the port ---
EXPOSE ${PORT}

# --- Start the application ---
# Use the PORT environment variable provided by Render
# Workers = 1 for single-process mode (simpler, lower memory on Render free tier)
# The app.main:app is the FastAPI application entry point
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "${PORT}"]
