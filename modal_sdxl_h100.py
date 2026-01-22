import modal
import os
import time
import uuid
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from models import JobInput, JobStatusData, JobSubmitResponse

# Import common logic
from sdxl_common import (
    build_image, 
    log_resource_usage, 
    patch_libraries, 
    SDXLEngine, 
    DEFAULT_MODEL, 
    MODELS, 
    LOCK_TIMEOUT
)

image = build_image()

app = modal.App("sdxl-multi-model-h100")

model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)
jobs = modal.Dict.from_name("sdxl-jobs", create_if_missing=True)

# Define FastAPI app
web_app = FastAPI(title="SDXL Multi-Model H100", description="Async Image Generation API (H100)")

web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@web_app.get("/", response_class=HTMLResponse)
async def status_page():
    return f"""
    <html>
        <head><title>SDXL Multi-Model Inference (H100)</title></head>
        <body style="font-family: sans-serif; padding: 2em; line-height: 1.5;">
            <h1>SDXL Multi-Model Inference Service (H100)</h1>
            <p>Status: <strong>Online</strong></p>
            <p>Interactive docs: <a href="/docs">/docs</a></p>
            <hr>
            <p><small>Modal Environment: <code>{os.environ.get('MODAL_ENVIRONMENT', 'production')}</code></small></p>
        </body>
    </html>
    """

def log_exception(msg):
    try:
        with open("/vol/debug.log", "a") as f:
            f.write(f"{time.ctime()}: {msg}\n")
    except Exception:
        pass

@web_app.get("/ping")
async def ping():
    return "pong"

@web_app.get("/logs")
async def get_logs():
    try:
        if os.path.exists("/vol/debug.log"):
            with open("/vol/debug.log", "r") as f:
                return Response(content=f.read(), media_type="text/plain")
        return "No logs"
    except Exception as e:
        return str(e)

@web_app.post("/generate")
async def generate_async(item: JobInput):
    """Submit a new generation job."""
    log_exception(f"Received job request for prompt: {item.prompt}")
    job_id = str(uuid.uuid4())
    try:
        jobs[job_id] = {"status": "queued", "updated_at": time.time(), "job_id": job_id}
        
        # Spawn background task
        log_exception(f"Spawning job {job_id}")
        Model().process_job.spawn(job_id, item)
        log_exception(f"Spawned job {job_id}")
        return JobSubmitResponse(job_id=job_id, status="queued")
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        log_exception(f"Error: {err}")
        return JSONResponse(status_code=500, content={"error": str(e), "traceback": err})

@web_app.get("/result/{job_id}")
@web_app.get("/jobs/{job_id}")
async def get_job_result(job_id: str):
    """Poll job status or get result."""
    job_data = jobs.get(job_id)
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job_data["status"] == "completed":
        # Check volume for file
        try:
            with open(f"/vol/jobs/{job_id}.png", "rb") as f:
                image_bytes = f.read()
            return Response(content=image_bytes, media_type="image/png")
        except FileNotFoundError:
             # Fallback if file missing
             return JSONResponse(content=job_data)
    else:
        return JSONResponse(content=job_data)

@app.function(
    image=image,
    network_file_systems={"/mnt/nfs": model_nfs},
    volumes={"/mnt/vol": model_volume},
    timeout=1800 
)
def migrate_model_file(filename: str):
    """Background task to migrate a single model from NFS to Volume."""
    import shutil
    import time
    
    src = f"/mnt/nfs/{filename}"
    dst = f"/mnt/vol/{filename}"
    lock_file = f"/mnt/nfs/{filename}.lock"
    
    if os.path.exists(lock_file):
        try:
            with open(lock_file, "r") as f:
                lock_time = float(f.read().strip())
            if time.time() - lock_time < LOCK_TIMEOUT:
                return
        except Exception:
            pass

    try:
        with open(lock_file, "w") as f:
            f.write(str(time.time()))
    except Exception:
        return

    try:
        if not os.path.exists(src):
            return
        if os.path.exists(dst):
            return
        
        shutil.copy2(src, dst)
        model_volume.commit()
    finally:
        try:
            if os.path.exists(lock_file):
                os.remove(lock_file)
        except Exception:
            pass

@app.cls(
    gpu="H100",
    image=image,
    volumes={"/vol": model_volume},
    network_file_systems={"/nfs": model_nfs},
    timeout=600,
    scaledown_window=300, 
    enable_memory_snapshot=True
)
class Model:
    @modal.enter()
    def setup_engine(self):
        """Initialize the SDXL engine."""
        import torch
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        
        patch_libraries()
        os.makedirs("/vol/jobs", exist_ok=True)
        
        # H100: Semaphore=6, Enable Optimizations
        self.engine = SDXLEngine(model_volume=model_volume, semaphore_limit=6)
        self.engine._load_model_pipeline(DEFAULT_MODEL, defer_gpu_move=True, enable_h100_optimizations=True)
        
        try:
             self.engine.generate(prompt="warmup", steps=1, width=1024, height=1024)
        except Exception:
             pass
        log_resource_usage("Container-Startup")

    @modal.method()
    def process_job(self, job_id: str, input_data: JobInput):
        """Background task for async generation."""
        import time
        import requests
        
        jobs[job_id] = {"status": "generating", "updated_at": time.time(), "job_id": job_id}
        
        try:
            width, height = input_data.width, input_data.height
            if input_data.aspect_ratio:
                 ar_map = {
                     "1:1": (1024, 1024), "16:9": (1344, 768), "9:16": (768, 1344),
                     "21:9": (1536, 640), "9:21": (640, 1536), "3:2": (1216, 832),
                     "2:3": (832, 1216), "4:5": (896, 1088), "5:4": (1088, 896)
                 }
                 width, height = ar_map.get(input_data.aspect_ratio, (1024, 1024))
            
            width = width or 1024
            height = height or 1024
            
            image_bytes = self.engine.generate(
                prompt=input_data.prompt,
                model_name=input_data.model,
                negative_prompt=input_data.negative_prompt,
                steps=input_data.steps,
                cfg=input_data.cfg,
                scheduler=input_data.scheduler,
                width=width,
                height=height,
                migrate_callback=migrate_model_file.spawn
            )
            
            with open(f"/vol/jobs/{job_id}.png", "wb") as f:
                f.write(image_bytes)
            model_volume.commit()
            
            jobs[job_id] = {"status": "completed", "updated_at": time.time(), "job_id": job_id}
            
            if input_data.webhook_url:
                try:
                    requests.post(input_data.webhook_url, json={"job_id": job_id, "status": "completed"}, timeout=5)
                except Exception:
                    pass

        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e), "updated_at": time.time(), "job_id": job_id}
            if input_data.webhook_url:
                try:
                    requests.post(input_data.webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)}, timeout=5)
                except Exception:
                    pass

    @modal.asgi_app()
    def web(self):
        return web_app

@app.local_entrypoint()
def sync():
    """Synchronize local models with Modal volume."""
    import os
    import time
    import subprocess
    
    print("\n[Sync] Starting model synchronization...")
    
    # Get files currently in volume
    try:
        print("[Sync] Fetching remote file list...")
        remote_files = set()
        for entry in model_volume.listdir("/"):
            remote_files.add(entry.path)
        print(f"[Sync] Found {len(remote_files)} files in volume.")
    except Exception as e:
        print(f"[Sync] Error listing volume: {e}")
        remote_files = set()

    required_files = set(MODELS.values())
    missing_files = required_files - remote_files
    
    if not missing_files:
        print("[Sync] All models are already synchronized!")
        return

    print(f"[Sync] {len(missing_files)} models need to be uploaded: {list(missing_files)}")
    
    for filename in missing_files:
        local_path = filename 
        if os.path.exists(local_path):
            size_gb = os.path.getsize(local_path) / (1024**3)
            print(f"[Sync] Uploading {filename} ({size_gb:.2f} GB) via CLI...")
            start_time = time.time()
            try:
                # Use Modal CLI for robust upload from local entrypoint
                subprocess.run(["modal", "volume", "put", "sdxl-model-volume", local_path], check=True)
                duration = time.time() - start_time
                speed = size_gb * 1024 / duration if duration > 0 else 0
                print(f"[Sync] Successfully uploaded {filename} in {duration:.2f}s ({speed:.1f} MB/s).")
            except subprocess.CalledProcessError as e:
                print(f"[Sync] Failed to upload {filename} via CLI: {e}")
            except Exception as e:
                print(f"[Sync] Unexpected error uploading {filename}: {e}")
        else:
            print(f"[Sync] Warning: Missing model {filename} not found locally at {os.path.abspath(local_path)}.")

    print("[Sync] Synchronization complete.\n")
