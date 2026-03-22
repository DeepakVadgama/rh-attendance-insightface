# RH AI Face Recognition Attendance System

A fully standalone, Dockerized Python service that performs high-speed face recognition and clustering using InsightFace and DBSCAN. It relies on a seamlessly integrated Google Cloud Run backend to securely and accurately process marathon/running club attendance photos.

## Key Features
- **Intelligent Enrollment Workflow:** Point `enroll.py` at a folder of group photos. It mathematically clusters identical faces and spins up a local Flask web UI so you only have to tag a runner *once*.
- **Local Embeddings:** Face data is baked safely into `embeddings.json` inside the Cloud Run container configuration. No external databases, external GCS buckets, or expensive dependencies.
- **Serverless Cold-Start Optimized:** The ~300MB `buffalo_l` ONNX AI model is automatically pulled during the Docker build sequence, meaning cold starts scaling from 0 to 1 on Cloud Run take less than two seconds.
- **Strict Security:** The backend blocks any request that doesn't supply the `API_KEY` validated explicitly through Cloud Run's environment configuration.

---

## 🚀 1. Local Setup

It is highly recommended to run the initial clustering script inside an isolated virtual environment.

```bash
# Set up a new Python environment
python3 -m venv venv
source venv/bin/activate

# Install machine learning dependencies
pip install -r requirements.txt
```

## 📸 2. Face Enrollment & Clustering

Gather your baseline group photos (photos where runners are clearly visible) and place them in a folder (e.g., `./baseline_photos`).

```bash
python enroll.py ./baseline_photos
```

The script will:
1. Extract and crop every visible face.
2. Group the identical faces together automatically.
3. Automatically launch a web app on `http://127.0.0.1:5000`. 

Open your browser to visually confirm the clusters, type the runner's name, and click "Save". The script will gracefully dump the numeric identities to `./embeddings.json` and exit.

## ☁️ 3. Cloud Deployment

Ensure you have the Google Cloud CLI installed. We have securely configured an exclusive `.gcloudignore` list that guarantees only the four required files are sent to the cloud, protecting your privacy and saving build time.

**Deploying Updates:** Note that `embeddings.json` is baked directly into your Cloud Run image. Whenever you run `enroll.py` and create new embeddings, you must re-run the deployment script to push the updated AI knowledge to the cloud:
```bash
./deploy.sh
```

This will deploy the fully self-contained Docker image securely to the `asia-south1` Mumbai Google Cloud Run region.

## 🌐 4. Frontend Integration

A pristine Vanilla JS UI leverages the backend natively via CORS. To authorize your website, append your secure API Key to the URL string (e.g., `rh-auto-attendance.html?api_key=my_secure_key`). 

The Javascript will asynchronously request predictions and construct the identified Session Roster dynamically! 

**Deploying UI Updates:** The frontend lives in your `deepakvadgama.github.io` repository. When you make changes to the frontend (`rh-auto-attendance.md`), simply commit and push your changes to GitHub to trigger a GitHub Pages rebuild.
