# Reproducibility Package for TAISAP Paper
# "Evaluating Prompt Injection Defenses for Educational LLM Tutors"
#
# Build: docker build -t taisap-repro .
# Run:   docker run -v $(pwd)/results:/app/results taisap-repro

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create results directory
RUN mkdir -p /app/results

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Default command: run full evaluation
CMD ["python", "scripts/run_full_evaluation.py"]
