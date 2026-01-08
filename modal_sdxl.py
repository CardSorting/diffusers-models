import modal
import os
import io
import threading
import gc
import time
from collections import OrderedDict

# Constants
LOCK_TIMEOUT = 1800 # 30 mins for migration lock

# Define the image with necessary dependencies
# psutil is added for resource telemetry
image = (
    modal.Image.debian_slim()
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("numpy", "Cython", "setuptools")
    .pip_install("torch", "torchvision")
    .pip_install(
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "fastapi[standard]",
        "realesrgan", 
        "basicsr",
        "psutil"
    )
    .add_local_file("nova_utils.py", "/root/nova_utils.py")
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

app = modal.App("sdxl-multi-model")

# Hybrid Storage: Volume (Primary/Fast) + NFS (Backup/Slow)
model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)

@app.function(
    image=modal.Image.debian_slim(),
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
    "cat-carrier": "catCarrier_v90.safetensors",
    "hassaku-illustrious": "hassakuXLIllustrious_v33.safetensors",
    "nova-furry-xl": "novaFurryXL_ilV140.safetensors",
    "perfect-illustrious": "perfectrsbmixIllustrious_definitivelambda.safetensors",
    "gray-color": "graycolor_v17.safetensors",
    "scyrax-pastel": "scyraxPastelCore_v121.safetensors",
    "ani-detox": "aniDetox_sketchsmith.safetensors",
    "animij-v7": "animij_v7.safetensors",
    "swijtspot-no1": "swijtspot_no1.safetensors",
    "wai-illustrious": "waiIllustriousSDXL_v160.safetensors"
}

UPSCALER_MODEL = "RealESRGAN_x4plus_anime_6B.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"

DEFAULT_MODEL = "cat-carrier"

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
    def load_default_model(self):
        """Pre-load the default model when the container starts."""
        patch_libraries()
        self.lock = threading.Lock()
        self.current_model = None
        self.pipe = None
        self.loaded_models = OrderedDict() # Cache for models in CPU RAM (LRU)
        self._load_model_pipeline(DEFAULT_MODEL, defer_gpu_move=True)
        log_resource_usage("Container-Startup")

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False):
        """Internal helper to load a specific model pipeline."""
        from diffusers import StableDiffusionXLPipeline
        import torch
        import time

        if model_name not in MODELS and model_name != "upscaler":
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(MODELS.keys())}")

        filename = MODELS.get(model_name) or UPSCALER_MODEL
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
        
        # Check Volume first (Fast Path)
        if os.path.exists(vol_path):
            try:
                size = os.path.getsize(vol_path)
                # SDXL models are typically > 5GB, upscaler is ~17MB
                min_size = 100 * 1024 * 1024 if model_name != "upscaler" else 10 * 1024 * 1024
                if size < min_size: 
                    print(f"[Warning] File {vol_path} is too small ({size} bytes). Deleting corrupt file.")
                    os.remove(vol_path)
                else:
                    load_path = vol_path
                    source_type = "VOLUME"
            except Exception as e:
                print(f"[Warning] Error checking volume file: {e}")

        # Fallback to NFS (Slow Path) or Download (First run)
        if load_path is None:
            if os.path.exists(nfs_path):
                print(f"Model NOT in Volume. Falling back to NFS: {nfs_path}")
                if not os.path.exists(lock_path):
                    print(f"Triggering background migration for {filename}...")
                    migrate_model_file.spawn(filename)
                load_path = nfs_path
                source_type = "NFS"
            elif model_name == "upscaler":
                 print(f"Upscaler model not found. Downloading...")
                 import requests
                 try:
                     response = requests.get(UPSCALER_URL, stream=True)
                     response.raise_for_status()
                     with open(vol_path, 'wb') as f:
                         for chunk in response.iter_content(chunk_size=8192):
                             f.write(chunk)
                     model_volume.commit()
                     print(f"Upscaler downloaded to {vol_path}")
                     load_path = vol_path
                     source_type = "DOWNLOAD"
                 except Exception as e:
                     raise RuntimeError(f"Failed to download upscaler: {e}")
            else:
                raise FileNotFoundError(f"Model {filename} not found in Volume OR NFS.")

        # Return early if it's just the upscaler (we just needed it on disk)
        if model_name == "upscaler":
            return

        start_time = time.time()

        # 1. Move current model to CPU cache
        if self.pipe is not None and self.current_model:
            print(f"Moving current model '{self.current_model}' to CPU cache...")
            self.pipe.to("cpu")
            self.loaded_models[self.current_model] = self.pipe
            self.pipe = None
            
        # 2. Clean VRAM
        torch.cuda.empty_cache()
        gc.collect()

        # 3. Check if target is in cache
        if model_name in self.loaded_models:
             print(f"Restoring model '{model_name}' from CPU cache...")
             self.pipe = self.loaded_models.pop(model_name)
             self.pipe.to("cuda")
             self.current_model = model_name
             print(f"Model '{model_name}' restored from cache in {time.time() - start_time:.2f}s.")
             log_resource_usage("Post-Cache-Restore")
             return

        # 4. Enforce cache limit (keep 2 cached + 1 active)
        while len(self.loaded_models) > 2: 
            removed_name, removed_pipe = self.loaded_models.popitem(last=False)
            print(f"Evicting '{removed_name}' from CPU cache to free RAM...")
            del removed_pipe
            gc.collect()

        # 5. Load from disk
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
            self.current_model = model_name
            device_status = "CPU (Deferred)" if defer_gpu_move else "GPU"
            print(f"Model '{model_name}' loaded successfully in {time.time() - load_start:.2f}s. Device: {device_status}")
            log_resource_usage("Post-Model-Load")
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

    @modal.fastapi_endpoint(docs=True)
    def web_inference(self, prompt: str, model: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None):
        """Web endpoint for inference."""
        from fastapi import Response
        image_bytes = self.run_inference(
            prompt=prompt, model_name=model, negative_prompt=negative_prompt,
            steps=steps, cfg=cfg, scheduler=scheduler, width=width, height=height
        )
        return Response(content=image_bytes, media_type="image/png")

    @modal.method()
    def run_inference(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None) -> bytes:
        """Run inference on the specified model."""
        from diffusers import EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler
        import torch
        import nova_utils
        import time

        target_width = width or 1024
        target_height = height or 1024

        model_config = nova_utils.get_model_config(model_name, prompt, negative_prompt)
        proc_prompt = model_config.get("prompt", prompt)
        proc_negative_prompt = model_config.get("negative_prompt", negative_prompt)
        do_hires_fix = model_config.get("hires_fix", False)
        
        print(f"Inference Start | Model: {model_name} | Hires: {do_hires_fix}")

        with self.lock:
            # Handle model switching and GPU movement
            if self.pipe is not None and self.pipe.device.type == "cpu":
                self.pipe.to("cuda")

            if self.current_model != model_name or self.pipe is None:
                self._load_model_pipeline(model_name)
            
            # Scheduler configuration
            if scheduler == "Euler a":
                self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
            elif scheduler == "DPM++ 2M Karras":
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, use_karras_sigmas=True)

            # Generate Base Image
            with torch.inference_mode():
                gen_width, gen_height = target_width, target_height
                if do_hires_fix:
                    final_width = (int(target_width * 1.5) // 8) * 8
                    final_height = (int(target_height * 1.5) // 8) * 8
                    print(f"Hires Resize: {gen_width}x{gen_height} -> {final_width}x{final_height}")

                base_image = self.pipe(
                    prompt=proc_prompt,
                    negative_prompt=proc_negative_prompt,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    width=gen_width,
                    height=gen_height,
                    output_type="pil"
                ).images[0]
                
                final_image = base_image

                # Hires Pass
                if do_hires_fix:
                    try:
                        from diffusers import StableDiffusionXLImg2ImgPipeline
                        from realesrgan import RealESRGANer
                        from basicsr.archs.rrdbnet_arch import RRDBNet
                        import numpy as np
                        from PIL import Image
                        
                        upscaler_path = f"/vol/{UPSCALER_MODEL}"
                        if not os.path.exists(upscaler_path):
                             self._load_model_pipeline("upscaler", defer_gpu_move=True)

                        # Upscale with R-ESRGAN
                        rrdb_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
                        upsampler = RealESRGANer(
                            scale=4, model_path=upscaler_path, model=rrdb_model, tile=0,
                            half=True if torch.cuda.is_available() else False, device=self.pipe.device
                        )
                        
                        img_np = np.array(base_image)
                        upscaled_np, _ = upsampler.enhance(img_np, outscale=4)
                        upscaled_pil = Image.fromarray(upscaled_np)
                        resized_pil = upscaled_pil.resize((final_width, final_height), resample=Image.LANCZOS)
                        
                        # Refine with Img2Img
                        use_half = torch.cuda.is_available()
                        refiner_pipe = StableDiffusionXLImg2ImgPipeline(**self.pipe.components)
                        if use_half: refiner_pipe.to("cuda")
                        
                        final_image = refiner_pipe(
                            prompt=proc_prompt,
                            negative_prompt=proc_negative_prompt,
                            image=resized_pil,
                            num_inference_steps=20,
                            strength=0.4,
                            guidance_scale=cfg,
                            target_size=(1024, 1024), 
                            original_size=(final_width, final_height), 
                            aesthetic_score=6.0,
                            negative_aesthetic_score=2.5,
                        ).images[0]
                        
                        del refiner_pipe
                        if use_half: torch.cuda.empty_cache()
                        log_resource_usage("Post-Hires-Fix")
                    except Exception as e:
                        print(f"Hires Fix Failed: {e}. Returning base image.")

            # Output bytes
            byte_stream = io.BytesIO()
            final_image.save(byte_stream, format="PNG")
            return byte_stream.getvalue()

@app.local_entrypoint()
def main():
    """Test entrypoint."""
    model_name = "wai-illustrious"
    prompt = "1girl, magical girl, vivid colors, high quality"
    print(f"Testing {model_name}...")
    try:
        image_bytes = Model().run_inference.remote(prompt=prompt, model_name=model_name)
        with open("test_output.png", "wb") as f:
            f.write(image_bytes)
        print("Success! Saved to test_output.png")
    except Exception as e:
        print(f"Test failed: {e}")
