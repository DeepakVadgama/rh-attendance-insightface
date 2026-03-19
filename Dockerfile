# Use a slim Python 3.9 base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies for OpenCV and InsightFace
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
# Insightface can be heavy, remove google-cloud-storage as it's no longer used
RUN sed -i '/google-cloud-storage/d' requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Download the buffalo_l model natively during the Docker build so there is no cold start latency
RUN python -c "import insightface; \
from insightface.app import FaceAnalysis; \
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']); \
app.prepare(ctx_id=0)"

# Copy the rest of the application
COPY main.py .
# If you haven't generated embeddings yet, create an empty one just so the container boots successfully
RUN touch embeddings.json

# You can overwrite embeddings.json by building AFTER enrolling, or copy it over explicitly like this:
COPY *embeddings.json . 

# Expose port 8080 (Cloud Run default)
ENV PORT=8080
EXPOSE $PORT

# Start the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
