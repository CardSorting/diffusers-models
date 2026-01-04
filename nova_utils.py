def get_nova_prompts(user_prompt: str, user_negative_prompt: str) -> tuple[str, str]:
    """
    Bolts on the specific activation prompts for the Nova Furry XL model.
    """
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

    # Prepend activation prompt to user prompt
    final_prompt = f"{activation_prompt}, {user_prompt}"
    
    # Append activation negative to user negative (or just set it if empty)
    if user_negative_prompt:
        final_negative = f"{user_negative_prompt}, {activation_negative}"
    else:
        final_negative = activation_negative
        
    return final_prompt, final_negative
