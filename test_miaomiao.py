import modal
from modal_sdxl import app, Model
from PIL import Image
import io

@app.local_entrypoint()
def test_main():
    print("Testing Miaomiao Harem Integration...")
    
    # Test 1: Default configuration (Auto-resolution)
    print("\n[Test 1] Running with defaults (expecting 896x1152)...")
    try:
        # Note: We don't pass width/height here to trigger the default logic
        image_bytes = Model().run_inference.remote(
            prompt="1girl, solo, looking at viewer, masterpiece",
            model_name="miaomiao-harem", 
            steps=25
        )
        img = Image.open(io.BytesIO(image_bytes))
        print(f"Success! Image size: {img.size}")
        if img.size == (896, 1152):
            print("✅ PASS: Resolution matches recommended default (896x1152).")
        else:
            print(f"❌ FAIL: Expected (896, 1152), got {img.size}")
        img.save("test_miaomiao_default.png")
        print("Saved to test_miaomiao_default.png")
    except Exception as e:
        print(f"❌ FAIL: Error during inference: {e}")

    # Test 2: Custom resolution
    print("\n[Test 2] Running with custom resolution (512x512)...")
    try:
        image_bytes = Model().run_inference.remote(
            prompt="1girl, solo, chibi, simple background",
            model_name="miaomiao-harem",
            width=512,
            height=512,
            steps=20
        )
        img = Image.open(io.BytesIO(image_bytes))
        print(f"Success! Image size: {img.size}")
        if img.size == (512, 512):
             print("✅ PASS: Resolution matches custom request (512x512).")
        else:
             print(f"❌ FAIL: Expected (512, 512), got {img.size}")
        img.save("test_miaomiao_custom.png")
        print("Saved to test_miaomiao_custom.png")
    except Exception as e:
         print(f"❌ FAIL: Error during inference: {e}")
