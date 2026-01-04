import modal
import os
import io
import threading
import gc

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
)

app = modal.App("sdxl-multi-model")

# NetworkFileSystem to store the large models
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)

# Model configuration
MODELS = {
    "cat-carrier": "/model/catCarrier_v90.safetensors",
    "hassaku-illustrious": "/model/hassakuXLIllustrious_v33.safetensors",
    "nova-furry-xl": "/model/novaFurryXL_ilV140.safetensors",
    "perfect-illustrious": "/model/perfectrsbmixIllustrious_definitivelambda.safetensors",
    "gray-color": "/model/graycolor_v17.safetensors",
    "scyrax-pastel": "/model/scyraxPastelCore_v121.safetensors",
    "ani-detox": "/model/aniDetox_sketchsmith.safetensors",
    "animij-v7": "/model/animij_v7.safetensors",
    "swijtspot-no1": "/model/swijtspot_no1.safetensors"
}
DEFAULT_MODEL = "cat-carrier"

@app.cls(
    gpu="A10G",  # A10G is good for SDXL
    image=image,
    network_file_systems={"/model": model_nfs},
    timeout=600,
    container_idle_timeout=300 # Keep container alive for 5 minutes after inactivity to preserve cache
)
class Model:
    @modal.enter()
    def load_default_model(self):
        """Pre-load the default model when the container starts."""
        self.lock = threading.Lock()
        self.current_model = None
        self.pipe = None
        self.loaded_models = {} # Cache for models in CPU RAM
        self._load_model_pipeline(DEFAULT_MODEL)

    def _load_model_pipeline(self, model_name: str):
        """Internal helper to load a specific model pipeline."""
        from diffusers import StableDiffusionXLPipeline
        import torch

        if model_name not in MODELS:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(MODELS.keys())}")

        model_path = MODELS[model_name]

        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}")
            # Try listing the directory to help debug
            try:
                print(f"Contents of /model: {os.listdir('/model')}")
            except:
                pass
            raise FileNotFoundError(f"Model file not found at {model_path}. Please upload it to the NetworkFileSystem.")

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
             print(f"Model '{model_name}' restored from cache.")
             return

        # 4. Enforce cache limit (evict oldest if > 1 to be safe with RAM)
        # Keeping 1 cached model + 1 active model = ~12-14GB RAM usage.
        # This allows fast toggling between at least 2 models.
        while len(self.loaded_models) > 1: 
            removed_name, removed_pipe = self.loaded_models.popitem()
            print(f"Evicting '{removed_name}' from CPU cache to free RAM...")
            del removed_pipe
            gc.collect()

        print(f"Loading model '{model_name}' from {model_path}...")
        try:
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                model_path,
                torch_dtype=torch.float16,
                use_safetensors=True
            )
            self.pipe.to("cuda")
            self.current_model = model_name
            print(f"Model '{model_name}' loaded successfully.")
        except Exception as e:
            print(f"Critical error loading model '{model_name}': {e}")
            self.current_model = None
            raise e

    @modal.fastapi_endpoint(docs=True)
    def web_inference(self, prompt: str, model: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a"):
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
            scheduler=scheduler
        )

        return Response(content=image_bytes, media_type="image/png")

    @modal.method()
    def run_inference(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a") -> bytes:
        """Run inference on the specified model."""
        from diffusers import EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler
        import torch
        import nova_utils

        # Apply Nova Furry specific prompt logic
        if model_name == "nova-furry-xl":
            prompt, negative_prompt = nova_utils.get_nova_prompts(prompt, negative_prompt)
            print(f"Applied Nova Furry prompts. New prompt: {prompt[:50]}...")

        # Synchronize access to the pipeline and model switching
        with self.lock:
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
        ("hassaku-illustrious", "output_hassaku.png"),
        ("nova-furry-xl", "output_nova.png"),
        ("perfect-illustrious", "output_perfect.png"),
        ("gray-color", "output_gray.png"),
        ("scyrax-pastel", "output_scyrax.png"),
        ("ani-detox", "output_ani.png"),
        ("animij-v7", "output_animij.png"),
        ("swijtspot-no1", "output_swijtspot.png")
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
                model_local_path = f"/Users/bozoegg/Desktop/diffusers-model/{os.path.basename(MODELS[model_name])}"
                print(f"Tip: Ensure the model is uploaded. Run: modal nfs put sdxl-model-vol {model_local_path} /{os.path.basename(MODELS[model_name])}")

