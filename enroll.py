import os
import sys
import cv2
import json
import base64
import numpy as np
import insightface
from sklearn.cluster import DBSCAN
from flask import Flask, request, render_template_string

# Initialize InsightFace using CPU
face_app = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

app = Flask(__name__)

# Global state to hold clustering results before saving
CLUSTERS = {}

def img_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

def process_photos(folder_path):
    print(f"Scanning {folder_path} for group photos...")
    all_faces = []
    
    for file in os.listdir(folder_path):
        if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = face_app.get(img)
        print(f"[{file}] Found {len(faces)} faces.")
        
        for face in faces:
            bbox = face.bbox.astype(int)
            # Add padding to crop for better visibility in UI
            x1, y1 = max(0, bbox[0]-10), max(0, bbox[1]-10)
            x2, y2 = min(img.shape[1], bbox[2]+10), min(img.shape[0], bbox[3]+10)
            crop = img[y1:y2, x1:x2]
            
            if crop.size == 0:
                continue
                
            all_faces.append({
                "embedding": face.embedding,
                "crop": img_to_base64(crop)
            })
            
    if not all_faces:
        print("No faces found in any photos!")
        sys.exit(1)
        
    print(f"\nTotal faces extracted: {len(all_faces)}. Running DBSCAN clustering...")
    
    embeddings = np.array([f["embedding"] for f in all_faces])
    
    # Normalize for cosine similarity
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Run DBSCAN
    # eps=0.4 with cosine metric corresponds to >0.6 similarity
    # min_samples=1 means even a single face that matches no one else forms its own cluster
    clustering = DBSCAN(eps=0.4, min_samples=1, metric='cosine').fit(embeddings_norm)
    
    clusters = {}
    for idx, label in enumerate(clustering.labels_):
        # We group noise as well (label -1 will be a distinct tag if they want to name it)
        if label not in clusters:
            clusters[label] = {"embeddings": [], "crops": []}
            
        clusters[label]["embeddings"].append(all_faces[idx]["embedding"])
        
        # Keep up to 6 crops per cluster to show the user in the UI
        if len(clusters[label]["crops"]) < 6:
            clusters[label]["crops"].append(all_faces[idx]["crop"])
            
    print(f"Found {len(clusters)} unique face cluster(s).")
    
    # Auto-matching with existing embeddings to propose names
    existing_embs = {}
    if os.path.exists("embeddings.json"):
        import shutil
        shutil.copy("embeddings.json", "embeddings_backup.json")
        print("Backed up existing embeddings -> embeddings_backup.json")
        try:
            with open("embeddings.json", "r") as f:
                existing_embs = json.load(f)
        except Exception as e:
            print(f"Warning: Could not read embeddings.json: {e}")
            
    for label, data in clusters.items():
        data["suggested_name"] = ""
        if not existing_embs:
            continue
            
        cluster_mean = np.mean(data["embeddings"], axis=0)
        cluster_mean = cluster_mean / np.linalg.norm(cluster_mean)
        
        best_name = ""
        best_sim = 0.0
        for name, emb in existing_embs.items():
            emb_vec = np.array(emb)
            sim = np.dot(cluster_mean, emb_vec)
            if sim > best_sim:
                best_sim = sim
                best_name = name
                
        # 0.55 similarity threshold for auto-naming
        if best_sim > 0.55:
            data["suggested_name"] = best_name

    return clusters

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Tag Face Clusters</title>
    <style>
        body { font-family: -apple-system, system-ui, sans-serif; background: #f8fafc; padding: 2rem; color: #1e293b; max-width: 900px; margin: 0 auto; }
        .cluster { background: white; padding: 1.5rem; border-radius: 12px; margin-bottom: 1.5rem; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); border: 1px solid #e2e8f0; }
        .crops { display: flex; gap: 12px; margin-bottom: 1rem; flex-wrap: wrap; }
        .crops img { height: 110px; border-radius: 6px; border: 1px solid #cbd5e1; object-fit: cover; }
        .input-group { display: flex; align-items: center; gap: 12px; }
        input[type="text"] { padding: 10px 14px; font-size: 16px; width: 320px; border: 2px solid #cbd5e1; border-radius: 6px; outline: none; transition: border 0.2s; }
        input[type="text"]:focus { border-color: #2563eb; }
        button { background: #2563eb; color: white; border: none; padding: 12px 24px; font-size: 16px; border-radius: 8px; cursor: pointer; font-weight: 600; box-shadow: 0 2px 4px rgba(37,99,235,0.2); }
        button:hover { background: #1d4ed8; }
        .header { margin-bottom: 2.5rem; text-align: center; }
        .header h1 { margin-bottom: 0.5rem; font-size: 2.5rem; }
        .header p { color: #64748b; font-size: 1.1rem; }
        .tag-count { color: #64748b; font-size: 0.95rem; background: #f1f5f9; padding: 4px 8px; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Tag Face Clusters</h1>
        <p>Review the clustered faces below. Provide a name for the recognized runner. Leave blank to skip that person.</p>
    </div>
    <form action="/save" method="POST">
        {% for cluster_id, data in clusters.items() %}
        <div class="cluster">
            <div class="crops">
                {% for crop in data.crops %}
                <img src="data:image/jpeg;base64,{{ crop }}" />
                {% endfor %}
            </div>
            <div class="input-group">
                <input type="text" name="cluster_{{ cluster_id }}" value="{{ data.suggested_name }}" placeholder="Type Name (Leave blank to skip)">
                <span class="tag-count">{{ data.embeddings|length }} occurrences</span>
            </div>
        </div>
        {% endfor %}
        
        <div style="position: sticky; bottom: 30px; background: white; padding: 20px; box-shadow: 0 -10px 25px rgba(0,0,0,0.1); border-radius: 12px; border: 1px solid #e2e8f0; display: flex; justify-content: space-between; align-items: center;">
            <span style="color: #64748b;">Faces left blank will not be stored.</span>
            <button type="submit">Save Embeddings & Exit</button>
        </div>
    </form>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, clusters=CLUSTERS)

@app.route("/save", methods=["POST"])
def save():
    final_embeddings = {}
    
    for key, value in request.form.items():
        if key.startswith("cluster_") and value.strip():
            cluster_id = int(key.split("_")[1])
            name = value.strip()
            
            embs = CLUSTERS[cluster_id]["embeddings"]
            avg = np.mean(embs, axis=0) # Average all references for high precision
            avg_normalized = avg / np.linalg.norm(avg)
            
            if name in final_embeddings:
                current = np.array(final_embeddings[name])
                combined = np.mean([current, avg_normalized], axis=0)
                final_embeddings[name] = (combined / np.linalg.norm(combined)).tolist()
            else:
                final_embeddings[name] = avg_normalized.tolist()

    with open("embeddings.json", "w") as f:
        json.dump(final_embeddings, f)
        
    try:
        import os
        if os.path.exists("embeddings_backup.json"):
            os.remove("embeddings_backup.json")
            print("Cleanup: Removed temporary embeddings_backup.json")
    except Exception as e:
        print(f"Warning: Could not remove backup: {e}")
        
    print(f"\nSaved {len(final_embeddings)} enrolled names to embeddings.json")
    
    # Graceful shutdown attempt (requires werkzeug environment)
    shutdown_func = request.environ.get('werkzeug.server.shutdown')
    if shutdown_func:
        shutdown_func()
    
    return """
    <div style="font-family: sans-serif; max-width: 600px; margin: 40px auto; padding: 20px; border-radius: 8px; border: 1px solid #2563eb; background: #eff6ff; color: #1e3a8a; text-align: center;">
        <h2>Success!</h2>
        <p>Embeddings saved to <b>embeddings.json</b>.</p>
        <p>You can close this tab and return to your terminal. The server is shutting down.</p>
    </div>
    """, 200

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python enroll.py <path_to_group_photos_folder>")
        sys.exit(1)
        
    folder = sys.argv[1]
    if not os.path.isdir(folder):
        print(f"Error: Directory '{folder}' not found.")
        sys.exit(1)
        
    CLUSTERS = process_photos(folder)
    
    print("\n==============================================")
    print(" READY FOR TAGGING")
    print("==============================================")
    print("Open http://127.0.0.1:5000 in your browser.")
    print("Press Ctrl+C to stop manually if needed.")
    print("==============================================\n")
    
    # Disable noisy werkzeug log output
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    
    app.run(host="127.0.0.1", port=5000)