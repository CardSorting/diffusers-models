import modal
import os
import io
import threading
import gc
import time

# Define the image with necessary dependencies
image = (
    modal.Image.debian_slim()
    .pip_install(
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "torch",
        "fastapi[standard]"
    )
    .add_local_file("nova_utils.py", "/root/nova_utils.py")
    .add_local_file("miaomiao_utils.py", "/root/miaomiao_utils.py")
)

app = modal.App("sdxl-multi-model")

# Hybrid Storage: Volume (Primary/Fast) + NFS (Backup/Slow)
model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)

# Helper function for background migration
@app.function(
    image=modal.Image.debian_slim(),
    network_file_systems={"/mnt/nfs": model_nfs},
    volumes={"/mnt/vol": model_volume},
    timeout=1800 # 30 mins max to copy a file
)
def migrate_model_file(filename: str):
    """Background task to migrate a single model from NFS to Volume."""
    import shutil
    import time
    
    src = f"/mnt/nfs/{filename}"
    dst = f"/mnt/vol/{filename}"
    
    print(f"[Migration] Starting migration for {filename}...")
    try:
        if not os.path.exists(src):
            print(f"[Migration] Error: Source file {src} not found.")
            return

        if os.path.exists(dst):
            print(f"[Migration] Target {dst} already exists. Skipping.")
            return

        # Simple file copy
        start_time = time.time()
        shutil.copy2(src, dst)
        model_volume.commit()
        duration = time.time() - start_time
        print(f"[Migration] Successfully migrated {filename} in {duration:.2f}s.")
        
    except Exception as e:
        print(f"[Migration] Failed to migrate {filename}: {e}")


# Model configuration
# Note: These paths are relative to the mount point.
# We will check /vol first, then /nfs.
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
    "miaomiao-harem": "miaomiaoHarem_v19.safetensors"
}
DEFAULT_MODEL = "cat-carrier"

@app.cls(
    gpu="A10G",  # A10G is good for SDXL
    image=image,
    volumes={"/vol": model_volume},       # Primary: Fast Volume
    network_file_systems={"/nfs": model_nfs}, # Backup: Slow NFS
    timeout=600,
    scaledown_window=300, # Keep container alive for 5 minutes after inactivity to preserve cache
    enable_memory_snapshot=True
)
class Model:
    @modal.enter()
    def load_default_model(self):
        """Pre-load the default model when the container starts."""
        self.lock = threading.Lock()
        self.current_model = None
        self.pipe = None
        self.loaded_models = {} # Cache for models in CPU RAM
        self._load_model_pipeline(DEFAULT_MODEL, defer_gpu_move=True)

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False):
        """Internal helper to load a specific model pipeline."""
        from diffusers import StableDiffusionXLPipeline
        import torch
        import time

        if model_name not in MODELS:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(MODELS.keys())}")

        filename = MODELS[model_name]
        vol_path = f"/vol/{filename}"
        nfs_path = f"/nfs/{filename}"
        
        # Determine load path
        load_path = None
        source_type = "UNKNOWN"
        
        # Check Volume first (Fast Path)
        if os.path.exists(vol_path):
            # Validation: Check file size (e.g. < 100MB is definitely corrupt for SDXL)
            try:
                size = os.path.getsize(vol_path)
                if size < 100 * 1024 * 1024: # 100MB
                    print(f"[Warning] File {vol_path} is too small ({size} bytes). Deleting corrupt file.")
                    os.remove(vol_path)
                else:
                    print(f"Model found in Volume (Fast Path): {vol_path}")
                    load_path = vol_path
                    source_type = "VOLUME"
            except Exception as e:
                print(f"[Warning] Error checking volume file: {e}")

        # Fallback to NFS if Volume failed or file was deleted
        if load_path is None:
            if os.path.exists(nfs_path):
                print(f"Model NOT in Volume. Falling back to NFS (Slow Path): {nfs_path}")
                print(f"Triggering background migration for {filename}...")
                # Fire and forget background migration
                migrate_model_file.spawn(filename)
                load_path = nfs_path
                source_type = "NFS"
            else:
                raise FileNotFoundError(f"Model {filename} not found in Volume ({vol_path}) OR NFS ({nfs_path}).")

        start_time = time.time()

        # 1. Move current model to CPU cache instead of deleting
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
             return

        # 4. Enforce cache limit (evict oldest if > 2)
        # Keeping 2 cached models + 1 active model = ~21GB RAM usage.
        # This allows fast toggling between 3 recently used models.
        while len(self.loaded_models) > 2: 
            removed_name, removed_pipe = self.loaded_models.popitem()
            print(f"Evicting '{removed_name}' from CPU cache to free RAM...")
            del removed_pipe
            gc.collect()

        print(f"Loading model '{model_name}' from {source_type} ({load_path})...")
        try:
            load_start = time.time()
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                load_path,
                torch_dtype=torch.float16,
                use_safetensors=True
            )
            if not defer_gpu_move:
                self.pipe.to("cuda")
            self.current_model = model_name
            device_status = "CPU (Deferred)" if defer_gpu_move else "GPU"
            print(f"Model '{model_name}' loaded successfully from {source_type} in {time.time() - load_start:.2f}s (Total: {time.time() - start_time:.2f}s). Device: {device_status}")
        except Exception as e:
            print(f"Critical error loading model '{model_name}': {e}")
            
            # Logic: If loading from Volume failed, it's likely corrupt. Delete it so next run works.
            if source_type == "VOLUME":
                print(f"[Recovery] Loading from Volume failed. Deleting corrupt file {vol_path} to force re-download.")
                try:
                    os.remove(vol_path)
                except Exception as del_e:
                    print(f"Failed to delete corrupt file: {del_e}")
            
            self.current_model = None
            raise e

    @modal.fastapi_endpoint(docs=True)
    def web_inference(self, prompt: str, model: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None):
        """
        Web endpoint for inference.
        Usage: GET /web_inference?prompt=...&model=hassaku-illustrious
        """
        from fastapi import Response

        image_bytes = self.run_inference.local(
            prompt=prompt,
            model_name=model,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg=cfg,
            scheduler=scheduler,
            width=width,
            height=height
        )

        return Response(content=image_bytes, media_type="image/png")

    @modal.method()
    def run_inference(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None) -> bytes:
        """Run inference on the specified model."""
        from diffusers import EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler
        import torch
        import nova_utils
        import miaomiao_utils
        import time

        # Set default resolution if not provided
        target_width = width or 1024
        target_height = height or 1024

        # Apply Nova Furry specific prompt logic
        if model_name == "nova-furry-xl":
            prompt, negative_prompt = nova_utils.get_nova_prompts(prompt, negative_prompt)
            print(f"Applied Nova Furry prompts. New prompt: {prompt[:50]}...")
        
        # Apply MiaoMiao Harem specific logic
        elif model_name == "miaomiao-harem":
            prompt, negative_prompt = miaomiao_utils.get_miaomiao_prompts(prompt, negative_prompt)
            print(f"Applied MiaoMiao prompts. New prompt: {prompt[:50]}...")
            
            # Apply recommended config if using defaults (likely user didn't specify)
            # or if width/height are None (user didn't specify)
            config = miaomiao_utils.get_miaomiao_config()
            
            if width is None and height is None:
                target_width = config["width"]
                target_height = config["height"]
                print(f"Using recommended resolution for MiaoMiao: {target_width}x{target_height}")
            
            # If cfg is default 7.0, switch to recommended 5.0
            if cfg == 7.0:
                cfg = config["cfg"]
                print(f"adjusted CFG to recommended: {cfg}")

        # Synchronize access to the pipeline and model switching
        with self.lock:
            # Check if model needs to be moved to GPU (restored from snapshot)
            if self.pipe is not None and self.pipe.device.type == "cpu":
                print(f"Moving model '{self.current_model}' from CPU to GPU (Post-Snapshot Init)...")
                move_start = time.time()
                self.pipe.to("cuda")
                print(f"Moved to GPU in {time.time() - move_start:.2f}s.")

            # Switch model if necessary

            if self.current_model != model_name or self.pipe is None:
                print(f"Switching from '{self.current_model}' to '{model_name}'...")
                self._load_model_pipeline(model_name)
            
            # Configure scheduler
            if scheduler == "Euler a":
                self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
            elif scheduler == "DPM++ 2M Karras":
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, use_karras_sigmas=True)
            else:
                print(f"Warning: Unknown scheduler '{scheduler}', using default.")

            print(f"Generating image with model: '{model_name}', prompt: '{prompt}', steps: {steps}, cfg: {cfg}, scheduler: {scheduler}")
            
            with torch.inference_mode():
                image = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    guidance_scale=cfg,
                    width=target_width,
                    height=target_height,
                ).images[0]

            # Convert to bytes
            byte_stream = io.BytesIO()
            image.save(byte_stream, format="PNG")
            return byte_stream.getvalue()

@app.local_entrypoint()
def main():
    """Test the models locally."""
    prompt = "high quality photo of a cat carrier"
    
    # Test cases: (model_name, filename)
    tests = [
        ("cat-carrier", "output_cat.png"),
        ("miaomiao-harem", "output_miaomiao.png"),
    ]

    for model_name, output_path in tests:
        print(f"\n--- Testing model: {model_name} ---")
        try:
            image_bytes = Model().run_inference.remote(
                prompt=prompt,
                model_name=model_name,
                steps=25,
                cfg=7.0,
                scheduler="Euler a"
            )

            with open(output_path, "wb") as f:
                f.write(image_bytes)
            
            print(f"Image saved to {output_path}")
        except Exception as e:
            print(f"Error during inference with {model_name}: {e}")
            if "FileNotFoundError" in str(e):
                filename = MODELS[model_name]
                print(f"Tip: Encure the model is uploaded to NFS or Volume. Checking: {filename}")
