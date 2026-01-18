import modal
import os
import io
import threading
import gc
import time
import uuid
from collections import OrderedDict
from typing import Optional, Literal
from pydantic import BaseModel, Field, validator
from models import InferenceParams, JobInput, JobStatusData, JobSubmitResponse

# Constants
LOCK_TIMEOUT = 1800 # 30 mins for migration lock

# Define the image with necessary dependencies
# psutil is added for resource telemetry
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.10")
    .env({"TORCH_CUDNN_V8_API_ENABLED": "1"})
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
    .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "fastapi[standard]",
        "psutil"
    )
    .run_commands("pip uninstall -y flash-attn", gpu="any")
    .add_local_file("nova_utils.py", "/root/nova_utils.py")
    .add_local_file("models.py", "/root/models.py")
)

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage."""
    try:
        import psutil
        import torch
        
        ram = psutil.virtual_memory()
        ram_usage = f"{ram.used / (1024**3):.2f}/{ram.total / (1024**3):.2f} GB ({ram.percent}%)"
        
        vram_status = "N/A"
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_status = f"{vram_alloc:.2f}GB alloc / {vram_res:.2f}GB res"
            
        print(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        print(f"[Telemetry] Error logging resources: {e}")


def patch_libraries():
    """Unifies all library monkey-patches (e.g., basicsr/torchvision fix)."""
    import sys
    import torchvision.transforms.functional as F
    import torchvision.transforms
    
    # basicsr incompatibility with torchvision 0.17+
    sys.modules["torchvision.transforms.functional_tensor"] = F
    if not hasattr(torchvision.transforms, "functional_tensor"):
        torchvision.transforms.functional_tensor = F
    print("[Init] Library patches applied.")

app = modal.App("sdxl-multi-model-a10g")

# Hybrid Storage: Volume (Primary/Fast) + NFS (Backup/Slow)
model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)
jobs = modal.Dict.from_name("sdxl-jobs", create_if_missing=True)

@app.function(
    image=image,
    network_file_systems={"/mnt/nfs": model_nfs},
    volumes={"/mnt/vol": model_volume},
    timeout=1800 
)
def migrate_model_file(filename: str):
    """Background task to migrate a single model from NFS to Volume with self-expiring locks."""
    import shutil
    import time
    
    src = f"/mnt/nfs/{filename}"
    dst = f"/mnt/vol/{filename}"
    lock_file = f"/mnt/nfs/{filename}.lock"
    
    # Check for stale lock
    if os.path.exists(lock_file):
        try:
            with open(lock_file, "r") as f:
                lock_time = float(f.read().strip())
            if time.time() - lock_time < LOCK_TIMEOUT:
                print(f"[Migration] Active lock for {filename} found. Skipping.")
                return
            else:
                print(f"[Migration] Stale lock for {filename} detected. Overwriting.")
        except Exception:
            pass # If lock is unreadable or malformed, overwrite it

    # Create lock with current timestamp
    try:
        with open(lock_file, "w") as f:
            f.write(str(time.time()))
    except Exception as e:
        print(f"[Migration] Failed to create lock file: {e}")
        return

    print(f"[Migration] Starting migration for {filename}...")
    try:
        if not os.path.exists(src):
            print(f"[Migration] Error: Source file {src} not found.")
            return

        if os.path.exists(dst):
            print(f"[Migration] Target {dst} already exists. Skipping.")
            return

        start_time = time.time()
        shutil.copy2(src, dst)
        model_volume.commit()
        duration = time.time() - start_time
        print(f"[Migration] Successfully migrated {filename} in {duration:.2f}s.")
        
    except Exception as e:
        print(f"[Migration] Failed to migrate {filename}: {e}")
    finally:
        # Remove lock
        try:
            if os.path.exists(lock_file):
                os.remove(lock_file)
        except Exception:
            pass

# Model configuration
MODELS = {
    "nova-furry-xl": "novaFurryXL_ilV140.safetensors",
    "perfect-illustrious": "perfectrsbmixIllustrious_definitivelambda.safetensors",
    "gray-color": "graycolor_v17.safetensors",
    "scyrax-pastel": "scyraxPastelCore_v121.safetensors",
    "ani-detox": "aniDetox_sketchsmith.safetensors",
    "animij-v7": "animij_v7.safetensors",
    "swijtspot-no1": "swijtspot_no1.safetensors",
    "wai-illustrious": "waiIllustriousSDXL_v160.safetensors"
}



DEFAULT_MODEL = "wai-illustrious"

# InferenceParams and its validators moved to models.py

class SDXLEngine:
    def __init__(self):
        # A10G has less VRAM (24GB) compared to H100 (80GB). 
        # Reducing semaphore to 1 to prevent OOM during concurrent heavy workloads or HiRes fix.
        self.lock = threading.Semaphore(1) 
        self.current_model = None
        self.pipe = None
        self.loaded_models = OrderedDict() # Cache for models in CPU RAM (LRU)

    def _verify_integrity(self, path: str, model_name: str) -> bool:
        """Checks if the file exists and has a reasonable size."""
        if not os.path.exists(path):
            return False
        try:
            size = os.path.getsize(path)
            # SDXL ~5GB
            min_size = 100 * 1024 * 1024
            if size < min_size:
                print(f"[Integrity] File {path} too small: {size} bytes.")
                return False
            return True
        except Exception as e:
            print(f"[Integrity] Error checking {path}: {e}")
            return False

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False):
        """Internal helper to load a specific model pipeline."""
        from diffusers import StableDiffusionXLPipeline
        import torch
        import time
        import gc

        # Aggressive cleanup before loading
        gc.collect()
        torch.cuda.empty_cache()

        if model_name not in MODELS:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(MODELS.keys())}")

        filename = MODELS.get(model_name)
        vol_path = f"/vol/{filename}"
        nfs_path = f"/nfs/{filename}"
        
        # Determine load path
        load_path = None
        source_type = "UNKNOWN"
        
        # Check if migration is in progress with stale lock protection
        lock_path = f"/nfs/{filename}.lock"
        if os.path.exists(lock_path):
            try:
                with open(lock_path, "r") as f:
                    lock_time = float(f.read().strip())
                if time.time() - lock_time > LOCK_TIMEOUT:
                    print(f"[Load] Stale lock for {filename} ignored.")
                else:
                    print(f"[Load] Active migration lock detected for {filename}. Waiting up to 30s...")
                    wait_start = time.time()
                    while os.path.exists(lock_path) and time.time() - wait_start < 30:
                        time.sleep(2)
            except Exception:
                pass
        
        # Ensure we have the latest view of the Volume
        try:
            model_volume.reload()
        except Exception as e:
            print(f"[Volume] Warning: Could not reload model_volume: {e}")
        
        # Check Volume first (Fast Path)
        if self._verify_integrity(vol_path, model_name):
            load_path = vol_path
            source_type = "VOLUME"
        else:
            if os.path.exists(vol_path):
                print(f"[Recovery] Deleting corrupt volume file: {vol_path}")
                os.remove(vol_path)

        # Fallback to NFS or Download
        if load_path is None:
            if self._verify_integrity(nfs_path, model_name):
                print(f"Model NOT in Volume. Falling back to NFS: {nfs_path}")
                # Diagnostics: List /vol to see what's actually there
                try:
                    vol_contents = os.listdir("/vol")
                    print(f"[/vol contents] {vol_contents}")
                except Exception as e:
                    print(f"[/vol diagnostic error] {e}")
                if not os.path.exists(lock_path):
                    # We defer migration spawn to the generate() call where the app is fully hydrated
                    # to avoid AssertionError in modal/image.py
                    pass
                load_path = nfs_path
                source_type = "NFS"


        start_time = time.time()

        if self.pipe is not None and self.current_model:
            print(f"Moving current model '{self.current_model}' to CPU cache...")
            self.pipe.to("cpu")
            self.loaded_models[self.current_model] = self.pipe
            self.pipe = None
            
        torch.cuda.empty_cache()
        gc.collect()

        if model_name in self.loaded_models:
             print(f"Restoring model '{model_name}' from CPU cache...")
             self.pipe = self.loaded_models.pop(model_name)
             self.pipe.to("cuda")
             self.current_model = model_name
             print(f"Model '{model_name}' restored from cache in {time.time() - start_time:.2f}s.")
             log_resource_usage("Post-Cache-Restore")
             return "CACHE"

        while len(self.loaded_models) > 1: 
            removed_name, removed_pipe = self.loaded_models.popitem(last=False)
            print(f"Evicting '{removed_name}' from CPU cache to free RAM...")
            del removed_pipe
            gc.collect()

        print(f"Loading model '{model_name}' from {source_type} ({load_path})...")
        try:
            load_start = time.time()
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                load_path,
                torch_dtype=dtype,
                use_safetensors=True
            )
            if not defer_gpu_move:
                self.pipe.to("cuda")
                self.pipe.unet.to(dtype=torch.float16)
                self.pipe.vae.to(dtype=torch.float16)

            # A10G Optimizations
            try:
                import torch
                print("[Optimization] Applying A10G optimizations (Eager Mode for Stability)...")
                # Channels Last allows for better memory layout on Tensor Cores
                self.pipe.unet.to(memory_format=torch.channels_last)
                self.pipe.vae.to(memory_format=torch.channels_last)
                
                # DISABLED compilation for maximum stability on A10G
                # print("[Optimization] Compiling UNet with torch.compile...")
                # try:
                #     self.pipe.unet = torch.compile(self.pipe.unet, mode="max-autotune", fullgraph=False)
                # except Exception as compile_error:
                #     print(f"[Optimization] UNet compilation failed, falling back to eager: {compile_error}")
                
                # specific throughput settings
                # ENABLE slicing and tiling for A10G memory safety
                self.pipe.enable_vae_slicing()
                self.pipe.enable_vae_tiling()
                
            except Exception as e:
                 print(f"[Optimization] Warning: Optimization failed: {e}")

            self.current_model = model_name
            device_status = "CPU (Deferred)" if defer_gpu_move else "GPU"
            print(f"Model '{model_name}' loaded successfully in {time.time() - load_start:.2f}s. Device: {device_status}")
            log_resource_usage("Post-Model-Load")
            return source_type
        except Exception as e:
            print(f"Critical error loading model '{model_name}': {e}")
            if source_type == "VOLUME":
                print(f"[Recovery] Deleting potentially corrupt file {vol_path}")
                try:
                    os.remove(vol_path)
                except Exception:
                    pass
            self.current_model = None
            raise e

    def generate(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None) -> bytes:
        """Run inference core logic with advanced telemetry and timeouts."""
        print(f"[{request_id}] Inference Start | Model: {model_name}")

        # Acquisition with timeout
        acquired = self.lock.acquire(timeout=60)
        if not acquired:
            raise RuntimeError(f"[{request_id}] Could not acquire inference lock after 60s")
        
        try:
            # Defensive: Clear cache before starting anything
            gc.collect()
            torch.cuda.empty_cache()
            # Model management
            mgmt_start = time.time()
            if self.pipe is not None and self.pipe.device.type == "cpu":
                self.pipe.to("cuda")

            if self.current_model != model_name or self.pipe is None:
                source_type = self._load_model_pipeline(model_name)
                # Trigger migration if we loaded from NFS (only in generate(), not during setup_engine)
                if source_type == "NFS":
                    filename = MODELS.get(model_name)
                    if filename:
                        lock_path = f"/nfs/{filename}.lock"
                        if not os.path.exists(lock_path):
                            print(f"[{request_id}] Triggering background migration for {filename}...")
                            try:
                                # Access function directly - this is safe in generate() context
                                migrate_model_file.spawn(filename)
                            except AssertionError as e:
                                # Handle case where app context isn't fully hydrated yet
                                print(f"[Migration] Skipping migration spawn (app not fully hydrated): {e}")
                            except Exception as e:
                                import traceback
                                error_detail = str(e)
                                traceback_str = traceback.format_exc()
                                print(f"[Migration] Warning: Could not spawn background migration: {error_detail}")
                                print(f"[Migration] Traceback: {traceback_str}")
            
            if scheduler == "Euler a":
                self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
            elif scheduler == "DPM++ 2M Karras":
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, use_karras_sigmas=True)
            timings["model_mgmt"] = time.time() - mgmt_start

            with torch.inference_mode():
                # Base Generation
                gen_start = time.time()
                
                base_image = self.pipe(
                    prompt=proc_prompt,
                    negative_prompt=proc_negative_prompt,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    width=target_width,
                    height=target_height,
                    output_type="pil"
                ).images[0]
                timings["base_inference"] = time.time() - gen_start
                
                final_image = base_image

            byte_stream = io.BytesIO()
            final_image.save(byte_stream, format="PNG")
            
            total_duration = time.time() - start_time
            print(f"[{request_id}] Inference Success | Total: {total_duration:.2f}s | {timings}")
            return byte_stream.getvalue()
        finally:
            # Defensive: Clear cache after generation
            gc.collect()
            torch.cuda.empty_cache()
            self.lock.release()

@app.cls(
    gpu="A10G",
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
        """Initialize the SDXL engine and pre-load default model."""
        import torch
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        
        patch_libraries()
        os.makedirs("/vol/jobs", exist_ok=True)
        self.engine = SDXLEngine()
        # Pre-load default model in CPU RAM for fast first request
        self.engine._load_model_pipeline(DEFAULT_MODEL, defer_gpu_move=True)
        
        # Warmup to trigger caching (compilation disabled but good for autoloading)
        print("[Warmup] Starting warmup inference...")
        try:
             # run 1 step inference
             self.engine.generate(prompt="warmup", steps=1, width=1024, height=1024)
             print("[Warmup] Completed successfully.")
        except Exception as e:
             print(f"[Warmup] Warning: Warmup failed: {e}")

        log_resource_usage("Container-Startup")

    @modal.fastapi_endpoint(method="GET")
    def status(self):
        """Friendly status page for browser access."""
        from fastapi.responses import HTMLResponse
        return HTMLResponse(content=f"""
            <html>
                <head><title>SDXL Multi-Model Inference (A10G)</title></head>
                <body style="font-family: sans-serif; padding: 2em; line-height: 1.5;">
                    <h1>SDXL Multi-Model Inference Service (A10G)</h1>
                    <p>Status: <strong>Online</strong></p>
                    <p>Interactive docs: <a href="/docs">/docs</a></p>
                    <hr>
                    <p><small>Modal Environment: <code>{os.environ.get('MODAL_ENVIRONMENT', 'production')}</code></small></p>
                </body>
            </html>
        """)

    @modal.fastapi_endpoint(method="GET", docs=True)
    def web_inference(
        self,
        prompt: str,
        model: str = DEFAULT_MODEL,
        negative_prompt: str = "",
        steps: int = 30,
        cfg: float = 7.0,
        scheduler: str = "Euler a",
        width: Optional[int] = None,
        height: Optional[int] = None
    ):
        """Web endpoint for inference with strict Pydantic validation."""
        from fastapi import Response, HTTPException
        try:
            # Validate parameters using Pydantic model
            params = InferenceParams(
                prompt=prompt,
                model=model,
                negative_prompt=negative_prompt,
                steps=steps,
                cfg=cfg,
                scheduler=scheduler,
                width=width,
                height=height
            )
            print(f"[API] web_inference v1.2 | Model: {params.model}")
            image_bytes = self.engine.generate(
                prompt=params.prompt, 
                model_name=params.model, 
                negative_prompt=params.negative_prompt,
                steps=params.steps, 
                cfg=params.cfg, 
                scheduler=params.scheduler, 
                width=params.width, 
                height=params.height
            )
            return Response(content=image_bytes, media_type="image/png")
        except Exception as e:
            import traceback
            error_detail = str(e)
            traceback_str = traceback.format_exc()
            print(f"[API Error] {error_detail}")
            print(f"[API Error Traceback] {traceback_str}")
            raise HTTPException(status_code=500, detail=error_detail)

    @modal.method()
    def run_inference(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None) -> bytes:
        """Run inference on the specified model (Modal Method)."""
        # Internal methods can still be called with raw params, or we could wrap in InferenceParams here too
        return self.engine.generate(
            prompt=prompt, model_name=model_name, negative_prompt=negative_prompt,
            steps=steps, cfg=cfg, scheduler=scheduler, width=width, height=height
        )

    @modal.method()
    def process_job(self, job_id: str, input_data: JobInput):
        """Background task for async generation."""
        import time
        
        # 1. Update status to generating
        jobs[job_id] = {"status": "generating", "updated_at": time.time(), "job_id": job_id}
        
        try:
            # 2. Run inference
            # Logic to handle aspect ratio -> width/height if needed
            width, height = input_data.width, input_data.height
            if input_data.aspect_ratio:
                 # Simple aspect ratio mapping
                 ar_map = {
                     "1:1": (1024, 1024),
                     "16:9": (1344, 768), 
                     "9:16": (768, 1344),
                     "21:9": (1536, 640),
                     "9:21": (640, 1536),
                     "3:2": (1216, 832),
                     "2:3": (832, 1216),
                     "4:5": (896, 1088),
                     "5:4": (1088, 896)
                 }
                 width, height = ar_map.get(input_data.aspect_ratio, (1024, 1024))

            # Ensure minimal dimensions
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
                height=height
            )
            
            # 3. Save to Volume
            with open(f"/vol/jobs/{job_id}.png", "wb") as f:
                f.write(image_bytes)
            model_volume.commit()
            
            # 4. Update status to completed
            jobs[job_id] = {"status": "completed", "updated_at": time.time(), "job_id": job_id}
            
            # 5. Webhook (Simple implementation)
            if input_data.webhook_url:
                import requests
                try:
                    requests.post(input_data.webhook_url, json={"job_id": job_id, "status": "completed"}, timeout=5)
                except Exception as e:
                    print(f"Webhook failed: {e}")

        except Exception as e:
            print(f"Job {job_id} failed: {e}")
            jobs[job_id] = {"status": "failed", "error": str(e), "updated_at": time.time(), "job_id": job_id}
            if input_data.webhook_url:
                import requests
                try:
                    requests.post(input_data.webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)}, timeout=5)
                except Exception:
                    pass

    @modal.fastapi_endpoint(method="POST", docs=True)
    def generate_async(self, item: JobInput):
        """Submit a new generation job."""
        import time
        import uuid
        
        job_id = str(uuid.uuid4())
        jobs[job_id] = {"status": "queued", "updated_at": time.time(), "job_id": job_id}
        
        # Spawn the background task
        self.process_job.spawn(job_id, item)
        
        return JobSubmitResponse(job_id=job_id, status="queued")

    @modal.fastapi_endpoint(method="GET", docs=True)
    def get_job_result(self, job_id: str):
        """Poll job status or get result."""
        from fastapi import Response, HTTPException
        
        job_data = jobs.get(job_id)
        if not job_data:
            raise HTTPException(status_code=404, detail="Job not found")
        
        if job_data["status"] == "completed":
            # Return image
            try:
                with open(f"/vol/jobs/{job_id}.png", "rb") as f:
                    image_bytes = f.read()
                return Response(content=image_bytes, media_type="image/png")
            except FileNotFoundError:
                 # Fallback if file missing but marked completed
                 return JobStatusData(**job_data)
        else:
            return JobStatusData(**job_data)

@app.local_entrypoint()
def main():
    """Test entrypoint."""
    model_name = "wai-illustrious"
    prompt = "1girl, magical girl, vivid colors, high quality"
    print(f"Testing {model_name}...")
    try:
        image_bytes = Model().run_inference.remote(prompt=prompt, model_name=model_name)
        with open("test_output_a10g.png", "wb") as f:
            f.write(image_bytes)
        print("Success! Saved to test_output_a10g.png")
    except Exception as e:
        print(f"Test failed: {e}")
