import os
import glob
import json
import time
import io
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import yaml

from models import get_model
from transforms import get_transforms
from data import _extract_id

app = FastAPI(title="DMV Biometric Security Suite Demo", version="1.0.0")

# Enable CORS for local testing / frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
def get_safe_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        if cc_major < 6:
            print(f"Warning: GPU compute capability ({cc_major}.{cc_minor}) is too old. Falling back to CPU.")
            return torch.device("cpu")
        x = torch.zeros(1, device="cuda")
        _ = x + 1
        return torch.device("cuda")
    except Exception as e:
        print(f"Warning: CUDA error ({e}). Falling back to CPU.")
        return torch.device("cpu")

device = get_safe_device()
model = None
eval_transform = None
model_info = {"status": "Not loaded", "params": 0, "device": str(device)}

# Global Enrolled Gallery for 1-N Identification
# Structure: { id_str: { "id": id_str, "name": display_name, "embedding": np.ndarray, "image_path": str } }
enrolled_gallery: Dict[str, Dict[str, Any]] = {}

def safe_extract_id(path: str) -> str:
    """Safely extract biometric ID from dataset path, falling back to clean filename if custom."""
    try:
        return _extract_id(path, "finger")
    except Exception:
        # Fallback for custom uploads or unhandled datasets
        norm = path.replace("\\", "/")
        parts = norm.split("/")
        if len(parts) >= 2:
            return f"{parts[-2]}_{os.path.splitext(parts[-1])[0]}"
        return os.path.splitext(os.path.basename(path))[0]

@app.on_event("startup")
def load_dmv_model():
    global model, eval_transform, model_info
    print(f"[{time.strftime('%X')}] Initializing DMV Biometric Server on {device}...")
    
    config_path = "configs/default_joint_config.yaml"
    ckpt_path = "dmv_best_model.pth"
    
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}")
        return
    if not os.path.exists(ckpt_path):
        print(f"Error: Checkpoint file not found at {ckpt_path}")
        return
        
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    
    # Initialize transform (using infer_transform to apply ExtractFingerprintForeground cropping)
    eval_transform = get_transforms(data_cfg.get("transform_name", "dmv"))["infer"]
    
    # Initialize model
    model = get_model(model_cfg["model_name"], model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    
    print(f"[{time.strftime('%X')}] Loading weights from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    
    model_info = {
        "status": "Ready",
        "params": round(n_params, 2),
        "device": str(device),
        "model_name": model_cfg["model_name"],
        "epoch": ckpt.get("epoch", "N/A")
    }
    print(f"[{time.strftime('%X')}] DMV Model successfully loaded ({n_params:.2f}M params)!")

def process_image_input(
    file_upload: Optional[UploadFile] = None,
    sample_path: Optional[str] = None
) -> torch.Tensor:
    """Helper to load image from UploadFile or local sample path and apply transforms."""
    if file_upload and file_upload.filename:
        try:
            content = file_upload.file.read()
            img = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file upload: {str(e)}")
    elif sample_path and os.path.exists(sample_path):
        try:
            img = Image.open(sample_path).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to open sample image: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="Must provide either a file upload or a valid sample path.")
        
    if eval_transform is None:
        raise HTTPException(status_code=500, detail="Model transforms not initialized.")
        
    tensor = eval_transform(img).unsqueeze(0).to(device)
    return tensor

def get_embedding(tensor: torch.Tensor) -> np.ndarray:
    """Extract normalized L2 embedding from Branch A."""
    with torch.no_grad(), torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
        embs, _ = model(tensor, branch="a")
    embs = F.normalize(embs, dim=1).float()
    return embs.cpu().numpy()[0]

def get_liveness_score(tensor: torch.Tensor) -> tuple[float, float]:
    """Extract liveness probability from Branch B.
       Returns (spoof_prob, live_prob).
       In dataset convention: Label 0 = Live (Bona Fide), Label 1 = Spoof (Attack).
    """
    with torch.no_grad(), torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
        _, logits = model(tensor, branch="b")
    spoof_prob = torch.sigmoid(logits).item()
    live_prob = 1.0 - spoof_prob
    return spoof_prob, live_prob

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/status")
def get_status():
    gallery_count = len(enrolled_gallery)
    return {
        "model": model_info,
        "gallery_enrolled": gallery_count
    }

@app.get("/api/samples")
def get_samples():
    """Return a curated list of live and spoof sample images from the data/ directory."""
    samples = {"live": [], "spoof": []}
    
    # Try to load some samples from pad_splits.json if available
    pad_split_file = "data/pad_splits.json"
    if os.path.exists(pad_split_file):
        try:
            with open(pad_split_file, "r") as f:
                splits = json.load(f)
            test_splits = splits.get("test", {})
            for finger, items in list(test_splits.items())[:30]:  # sample up to 30 fingers
                for path, label in items[:2]: # take up to 2 samples per finger
                    if os.path.exists(path):
                        entry = {
                            "path": path,
                            "filename": os.path.basename(path),
                            "finger": finger,
                            "dataset": path.split("/")[1] if "/" in path else "dataset"
                        }
                        if label == 0 and len(samples["live"]) < 24:
                            samples["live"].append(entry)
                        elif label == 1 and len(samples["spoof"]) < 24:
                            samples["spoof"].append(entry)
        except Exception as e:
            print(f"Error reading pad_splits.json: {e}")
            
    # Fallback / supplement: scan some directories directly
    if len(samples["live"]) < 10:
        live_paths = glob.glob("data/LivDet/**/Live/**/*.png", recursive=True)[:15] + \
                     glob.glob("data/CASIA-FSA/**/*.bmp", recursive=True)[:15]
        for p in live_paths:
            if os.path.exists(p):
                samples["live"].append({
                    "path": p,
                    "filename": os.path.basename(p),
                    "finger": safe_extract_id(p),
                    "dataset": p.split("/")[1] if "/" in p else "dataset"
                })
    if len(samples["spoof"]) < 10:
        spoof_paths = glob.glob("data/LivDet/**/Spoof/**/*.png", recursive=True)[:25]
        for p in spoof_paths:
            if os.path.exists(p):
                samples["spoof"].append({
                    "path": p,
                    "filename": os.path.basename(p),
                    "finger": safe_extract_id(p),
                    "dataset": p.split("/")[1] if "/" in p else "dataset"
                })
                
    return samples

@app.get("/api/sample-image")
def get_sample_image(path: str = Query(..., description="Relative path to image in data/")):
    """Serve local sample images securely from the data/ folder."""
    clean_path = os.path.normpath(path)
    if not clean_path.startswith("data/") or ".." in clean_path:
        raise HTTPException(status_code=403, detail="Access denied. Path must be within data/ directory.")
    if not os.path.exists(clean_path):
        raise HTTPException(status_code=404, detail="Image file not found.")
    return FileResponse(clean_path)

@app.get("/api/folders")
def get_folders():
    """List available dataset subfolders under data/ that contain images for gallery enrollment."""
    folders = []
    data_root = "data"
    if not os.path.exists(data_root):
        return folders
        
    # Check common dataset directories
    subdirs = [os.path.join(data_root, d) for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    
    for subdir in sorted(subdirs):
        # find all images inside
        imgs = []
        for ext in ("*.png", "*.jpg", "*.bmp", "*.tif"):
            imgs.extend(glob.glob(os.path.join(subdir, "**", ext), recursive=True))
        if imgs:
            # Let's also group by sub-collections if it's large like FVC or LivDet
            if "FVC" in subdir or "LivDet" in subdir:
                # Find level 3 folders
                sub_collections = set()
                for img_path in imgs:
                    parts = img_path.split(os.sep)
                    if len(parts) >= 4:
                        sub_coll = os.sep.join(parts[:4])
                        sub_collections.add(sub_coll)
                for sc in sorted(sub_collections):
                    sc_imgs = [p for p in imgs if p.startswith(sc)]
                    if sc_imgs:
                        folders.append({
                            "path": sc,
                            "name": sc.replace("data/", ""),
                            "image_count": len(sc_imgs)
                        })
            else:
                folders.append({
                    "path": subdir,
                    "name": subdir.replace("data/", ""),
                    "image_count": len(imgs)
                })
    return folders

# ---------------------------------------------------------------------------
# Task 1: Authentication (1-to-1 Verification)
# ---------------------------------------------------------------------------

@app.post("/api/authenticate")
async def authenticate(
    probe_file: Optional[UploadFile] = File(None),
    probe_path: Optional[str] = Form(None),
    ref_file: Optional[UploadFile] = File(None),
    ref_path: Optional[str] = Form(None),
    threshold: float = Form(0.1639, description="Similarity threshold for verification"),
    spoof_threshold: float = Form(0.6172, description="Spoof probability threshold")
):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
        
    start_t = time.time()
    
    # Process inputs
    probe_tensor = process_image_input(probe_file, probe_path)
    ref_tensor = process_image_input(ref_file, ref_path)
    
    # Extract embeddings (Branch A)
    probe_emb = get_embedding(probe_tensor)
    ref_emb = get_embedding(ref_tensor)
    
    # Cosine similarity
    sim = float(np.dot(probe_emb, ref_emb))
    verified = sim >= threshold
    
    # Extract liveness scores (Branch B) for security check
    probe_spoof, probe_live = get_liveness_score(probe_tensor)
    ref_spoof, ref_live = get_liveness_score(ref_tensor)
    
    elapsed_ms = round((time.time() - start_t) * 1000, 1)
    
    return {
        "verified": verified,
        "similarity": round(sim, 4),
        "threshold": threshold,
        "probe_liveness": {
            "spoof_prob": round(probe_spoof, 4),
            "live_prob": round(probe_live, 4),
            "verdict": "SPOOF" if probe_spoof >= spoof_threshold else "LIVE"
        },
        "ref_liveness": {
            "spoof_prob": round(ref_spoof, 4),
            "live_prob": round(ref_live, 4),
            "verdict": "SPOOF" if ref_spoof >= spoof_threshold else "LIVE"
        },
        "inference_ms": elapsed_ms
    }

# ---------------------------------------------------------------------------
# Task 2: Identification (1-to-N Search)
# ---------------------------------------------------------------------------

@app.get("/api/gallery")
def list_gallery():
    """Return all currently enrolled subjects in the 1-to-N gallery."""
    items = []
    for id_str, data in enrolled_gallery.items():
        items.append({
            "id": id_str,
            "name": data["name"],
            "image_path": data["image_path"]
        })
    return {"gallery": items, "total": len(items)}

@app.post("/api/gallery/clear")
def clear_gallery():
    """Clear all enrolled subjects."""
    enrolled_gallery.clear()
    return {"status": "success", "message": "Gallery cleared.", "total": 0}

@app.delete("/api/gallery/{id_str}")
def delete_gallery_item(id_str: str):
    """Delete a single subject from the gallery by ID."""
    if id_str in enrolled_gallery:
        del enrolled_gallery[id_str]
        return {"status": "success", "message": f"ID {id_str} deleted.", "total": len(enrolled_gallery)}
    raise HTTPException(status_code=404, detail=f"ID '{id_str}' not found in gallery.")


@app.post("/api/gallery/enroll-folder")
def enroll_folder(
    folder_path: str = Form(..., description="Path to folder under data/"),
    max_images: int = Form(50, description="Max number of distinct IDs to enroll")
):
    """Enroll images from a dataset folder into the 1-to-N gallery."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
        
    clean_path = os.path.normpath(folder_path)
    if not os.path.exists(clean_path):
        raise HTTPException(status_code=404, detail="Folder not found.")
        
    # Find all images
    imgs = []
    for ext in ("*.png", "*.jpg", "*.bmp", "*.tif"):
        imgs.extend(glob.glob(os.path.join(clean_path, "**", ext), recursive=True))
        
    if not imgs:
        raise HTTPException(status_code=400, detail="No images found in folder.")
        
    # Group by subject/finger ID so we enroll 1 representative per ID
    id_to_img = {}
    for img_p in imgs:
        id_str = safe_extract_id(img_p)
        if id_str not in id_to_img:
            id_to_img[id_str] = img_p
        if len(id_to_img) >= max_images:
            break
            
    enrolled_count = 0
    for id_str, img_p in id_to_img.items():
        try:
            tensor = process_image_input(sample_path=img_p)
            emb = get_embedding(tensor)
            enrolled_gallery[id_str] = {
                "id": id_str,
                "name": id_str,
                "embedding": emb,
                "image_path": img_p
            }
            enrolled_count += 1
        except Exception as e:
            print(f"Skipping {img_p}: {e}")
            
    return {
        "status": "success",
        "enrolled_in_batch": enrolled_count,
        "total_gallery": len(enrolled_gallery)
    }

@app.post("/api/gallery/enroll-batch-upload")
def enroll_batch_upload(
    files: List[UploadFile] = File(...),
    max_images: int = Form(50, description="Max number of distinct IDs to enroll")
):
    """Enroll images uploaded directly from user's machine (folder or multiple files)."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
        
    enrolled_count = 0
    for file in files:
        if not file.filename:
            continue
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            continue
            
        id_str = safe_extract_id(file.filename)
        if id_str in enrolled_gallery:
            continue
        if len(enrolled_gallery) >= max_images:
            break
            
        try:
            tensor = process_image_input(file_upload=file)
            emb = get_embedding(tensor)
            enrolled_gallery[id_str] = {
                "id": id_str,
                "name": id_str,
                "embedding": emb,
                "image_path": f"upload_{file.filename}"
            }
            enrolled_count += 1
        except Exception as e:
            print(f"Skipping {file.filename}: {e}")
            
    return {
        "status": "success",
        "enrolled_in_batch": enrolled_count,
        "total_gallery": len(enrolled_gallery)
    }

@app.post("/api/gallery/enroll-image")
async def enroll_image(
    image_file: Optional[UploadFile] = File(None),
    image_path: Optional[str] = Form(None),
    identity_name: str = Form(..., description="Unique Identity Name or ID")
):
    """Enroll a new identity into the gallery via an image upload or path."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    if not identity_name or not identity_name.strip():
        raise HTTPException(status_code=400, detail="Identity Name is required.")
        
    id_str = identity_name.strip()
    tensor = process_image_input(image_file, image_path)
    emb = get_embedding(tensor)
    
    # Store path or marker
    stored_path = image_path if image_path else "uploaded_image"
    if image_file and image_file.filename:
        # Save temporary thumbnail in scratch or static if needed, or just note upload name
        stored_path = f"upload_{image_file.filename}"
        
    enrolled_gallery[id_str] = {
        "id": id_str,
        "name": id_str,
        "embedding": emb,
        "image_path": stored_path
    }
    
    return {
        "status": "success",
        "enrolled_id": id_str,
        "total_gallery": len(enrolled_gallery)
    }

@app.post("/api/identify")
async def identify(
    probe_file: Optional[UploadFile] = File(None),
    probe_path: Optional[str] = Form(None),
    top_k: int = Form(5, description="Number of top matches to return"),
    spoof_threshold: float = Form(0.6172, description="Spoof probability threshold")
):
    """1-to-N identification matching probe against enrolled gallery."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    if not enrolled_gallery:
        raise HTTPException(status_code=400, detail="Gallery is empty. Please enroll a folder or add images first.")
        
    start_t = time.time()
    probe_tensor = process_image_input(probe_file, probe_path)
    probe_emb = get_embedding(probe_tensor)
    probe_spoof, probe_live = get_liveness_score(probe_tensor)
    
    # Compare with all gallery embeddings
    results = []
    for id_str, data in enrolled_gallery.items():
        sim = float(np.dot(probe_emb, data["embedding"]))
        results.append({
            "id": id_str,
            "name": data["name"],
            "similarity": round(sim, 4),
            "image_path": data["image_path"]
        })
        
    # Sort descending
    results.sort(key=lambda x: x["similarity"], reverse=True)
    top_results = results[:top_k]
    
    elapsed_ms = round((time.time() - start_t) * 1000, 1)
    
    return {
        "top_matches": top_results,
        "total_enrolled": len(enrolled_gallery),
        "inference_ms": elapsed_ms,
        "probe_liveness": {
            "spoof_prob": round(probe_spoof, 4),
            "live_prob": round(probe_live, 4),
            "verdict": "SPOOF" if probe_spoof >= spoof_threshold else "LIVE"
        }
    }

# ---------------------------------------------------------------------------
# Task 3: Spoof Detection (PAD)
# ---------------------------------------------------------------------------

@app.post("/api/detect_spoof")
async def detect_spoof(
    image_file: Optional[UploadFile] = File(None),
    image_path: Optional[str] = Form(None),
    threshold: float = Form(0.6172, description="Spoof probability threshold (>= threshold is classified as Spoof)")
):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
        
    start_t = time.time()
    tensor = process_image_input(image_file, image_path)
    
    # Branch B logits
    with torch.no_grad(), torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
        _, logits = model(tensor, branch="b")
        
    raw_logit = logits.item()
    spoof_prob = torch.sigmoid(logits).item()
    live_prob = 1.0 - spoof_prob
    
    is_spoof = spoof_prob >= threshold
    verdict = "SPOOF / ATTACK" if is_spoof else "BONA FIDE / LIVE"
    
    elapsed_ms = round((time.time() - start_t) * 1000, 1)
    
    return {
        "verdict": verdict,
        "is_spoof": is_spoof,
        "spoof_probability": round(spoof_prob, 4),
        "live_probability": round(live_prob, 4),
        "threshold": threshold,
        "raw_logit": round(raw_logit, 4),
        "inference_ms": elapsed_ms
    }

# Disable caching for static files during development
@app.middleware("http")
async def add_no_cache_header(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.endswith((".html", ".js", ".css")) or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# Serve static frontend
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
