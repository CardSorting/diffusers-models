import requests
import time
import os

# A10G Endpoint URL
BASE_URL = "https://mariecoderinc--sdxl-multi-model-a10g-model-web-app.modal.run"

MODELS_TO_TEST = [
    "hassaku-xl",
    "rin-anime-blend",
    "rin-anime-popcute"
]

PROMPT = "1girl, solo, anime style, high quality, masterpiece, vivid colors"

def test_models():
    print(f"Testing new models against: {BASE_URL}")
    print("-" * 50)
    
    for model in MODELS_TO_TEST:
        print(f"\n[Testing Model: {model}]")
        
        # 1. Submit Job
        submit_url = f"{BASE_URL}/generate"
        payload = {
            "prompt": PROMPT,
            "model": model,
            "steps": 25,
            "width": 1024,
            "height": 1024
        }
        
        try:
            r = requests.post(submit_url, json=payload)
            r.raise_for_status()
            job_id = r.json()["job_id"]
            print(f"Submitted. Job ID: {job_id}")
        except Exception as e:
            print(f"Failed to submit {model}: {e}")
            continue

        # 2. Poll Result
        poll_url = f"{BASE_URL}/result/{job_id}"
        start_poll = time.time()
        completed = False
        
        while time.time() - start_poll < 600: # 10 min timeout
            try:
                r = requests.get(poll_url)
                
                # Check if it's an image response
                if r.headers.get("content-type") == "image/png":
                    filename = f"test_{model}.png"
                    with open(filename, "wb") as f:
                        f.write(r.content)
                    print(f"Success! {model} generated in {time.time() - start_poll:.1f}s. Saved to {filename}")
                    completed = True
                    break
                
                # Otherwise parse JSON status
                data = r.json()
                status = data.get("status")
                print(f"  Status: {status}...", end="\r")
                
                if status == "failed":
                    print(f"  Job failed: {data.get('error')}")
                    break
                
                time.sleep(5)
            except Exception as e:
                print(f"  Polling error: {e}")
                time.sleep(5)
        
        if not completed:
            print(f"  Timed out or failed for {model}.")

    print("\n" + "=" * 50)
    print("Test run finished.")

if __name__ == "__main__":
    test_models()
