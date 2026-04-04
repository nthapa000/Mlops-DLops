# CPU-only PyTorch image — no CUDA required
FROM python:3.10-slim

WORKDIR /workspace

# Set environment variables for better CPU performance and logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=32 \
    MKL_NUM_THREADS=32 \
    TOKENIZERS_PARALLELISM=false \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies (including support for OpenCV/PIL if needed)
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies (CPU torch)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose Jupyter port
EXPOSE 8888

# Start Jupyter (no token, easy access on college server)
CMD ["jupyter", "notebook", \
     "--ip=0.0.0.0", "--port=8888", \
     "--no-browser", "--allow-root", \
     "--NotebookApp.token=''", \
     "--NotebookApp.password=''"]
