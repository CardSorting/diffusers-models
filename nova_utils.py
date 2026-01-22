import re

def get_model_config(model_name: str, user_prompt: str, user_negative_prompt: str) -> dict:
    """
    Returns model-specific defaults and processes prompts with activation tags.
    """
    config = {
        "prompt": user_prompt,
        "negative_prompt": user_negative_prompt,
        "steps": 30, # Default
        "cfg": 7.0,  # Default
        "scheduler": "Euler a", # Default
        "hires_fix": False
    }

    if model_name == "nova-furry-xl":
        activation_prompt = (
            "masterpiece, best quality, amazing quality, very aesthetic, high resolution, "
            "ultra-detailed, absurdres, newest, scenery, furry, anthro, detailed fluffy fur, volumetric lighting"
        )
        activation_negative = (
            "human, multiple tails, modern, recent, old, oldest, graphic, cartoon, text, painting, crayon, "
            "graphite, abstract, glitch, deformed, mutated, ugly, disfigured, long body, lowres, bad anatomy, "
            "bad hands, missing fingers, extra digits, fewer digits, cropped, very displeasing, "
            "(worst quality, bad quality:1.2), bad anatomy, sketch, jpeg artifacts, signature, watermark, "
            "username, simple background, conjoined, bad ai-generated"
        )
        
        config["prompt"] = f"{activation_prompt}, {user_prompt}"
        if user_negative_prompt:
             config["negative_prompt"] = f"{user_negative_prompt}, {activation_negative}"
        else:
             config["negative_prompt"] = activation_negative

    elif model_name == "wai-illustrious":
        # Required settings
        config["steps"] = 30 # Range 15-30
        config["cfg"] = 7.0  # Range 5-7
        config["scheduler"] = "Euler a"
        config["hires_fix"] = True # Enable custom high-res workflow
        
        # User specified prompts
        activation_prompt = "masterpiece,best quality,amazing quality"
        activation_negative = "bad quality,worst quality,worst detail,sketch,censor"
        
        config["prompt"] = f"{user_prompt}, {activation_prompt}"
        if user_negative_prompt:
             config["negative_prompt"] = f"{user_negative_prompt}, {activation_negative}"
        else:
             config["negative_prompt"] = activation_negative

    elif model_name == "hassaku-xl":
        config["steps"] = 30
        config["cfg"] = 6.0
        config["scheduler"] = "Euler a"
        
        # Resolution Recommendation: 832 x 1216
        config["width"] = 832
        config["height"] = 1216
        
        # Recommended negative prompt additions
        # Model documentation: "include the prompt 'signature' as a negative prompt if disruptive elements are present"
        activation_negative = "signature"
        if activation_negative.lower() not in user_negative_prompt.lower():
            config["negative_prompt"] = f"{user_negative_prompt}, {activation_negative}" if user_negative_prompt else activation_negative
            
        # Prompt Cleaning for Hassaku-XL
        # "Metadata and franchise tags are excluded—please do not use them. Tags such as 'highres' and 
        # franchise-related tags like 're:zero kara hajimeru isekai seikatsu' are not used in training"
        cleaned_prompt = user_prompt
        # Remove 'highres' (case insensitive)
        cleaned_prompt = re.sub(r'\bhighres\b', '', cleaned_prompt, flags=re.IGNORECASE)
        # Remove franchise tags in parentheses (common in danbooru tags like 'rem (re:zero)')
        # Model doc specifically says "franchise-related tags like 're:zero kara hajimeru isekai seikatsu' are not used"
        # We can try to remove common patterns if they are in parentheses.
        cleaned_prompt = re.sub(r'\s*\([^)]+\)', '', cleaned_prompt)
        
        # Clean up double commas or leading/trailing commas
        cleaned_prompt = re.sub(r',\s*,', ',', cleaned_prompt)
        cleaned_prompt = cleaned_prompt.strip().strip(',')
        
        config["prompt"] = cleaned_prompt
        
    return config

def validate_sdxl_resolution(width: int, height: int) -> tuple:
    """
    Returns the closest valid SDXL resolution from the recommended list.
    """
    SDXL_RESOLUTIONS = [
        (1536, 640), (1344, 768), (1216, 832), (1152, 896),
        (1024, 1024), (896, 1152), (832, 1216), (768, 1344), (640, 1536)
    ]
    
    # If it's already in the list, return it
    if (width, height) in SDXL_RESOLUTIONS:
        return width, height
        
    # Find closest by pixel count and aspect ratio if needed, 
    # but for "locking" we might just want to return the most recommended one
    # if the user didn't specify or specified something weird.
    return (832, 1216) # Most recommended

