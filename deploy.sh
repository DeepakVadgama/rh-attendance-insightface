#!/bin/bash
set -e

# Select the Google Cloud Project
echo "Setting project to rh-attendance-490717..."
gcloud config set project rh-attendance-490717

# Deploy to Cloud Run
# Note: .gcloudignore ensures venv, caches, and test photos are NOT uploaded
echo "Deploying rh-attendance service to Cloud Run..."
gcloud run deploy rh-attendance \
  --source . \
  --region asia-south1 \
  --memory 2Gi \
  --cpu 2 \
  --set-env-vars="API_KEY=very-simple-long-api-key" \
  --allow-unauthenticated

echo "Deployment complete!"
