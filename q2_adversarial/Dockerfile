# GPU-accelerated (falls back to CPU gracefully)
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn9-runtime

WORKDIR /workspace

# Set environment variables for better CPU performance and logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=32 \
    MKL_NUM_THREADS=32 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Run the adversarial script by default
CMD ["python", "q2_adversarial.py"]
