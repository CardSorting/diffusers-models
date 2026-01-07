def get_miaomiao_prompts(user_prompt: str, user_negative_prompt: str) -> tuple[str, str]:
    """
    Bolts on the specific activation prompts for the MiaoMiao Harem V1.9 model.
    """
    # Recommended positive prompt suffix
    activation_prompt_suffix = (
        ", masterpiece, best quality, absurdres, newest, very aesthetic, amazing quality, "
        "highres, sensitive, highres, ultra detailed, best anatomy, HDR, 8K, "
        "high detail RAW color art, high contrast"
    )
    
    # Recommended negative prompt
    activation_negative = (
        "(bad hands,mutated hands and fingers:1.2),lowres,(bad),bad feet,text,error,fewer,extra,"
        "missing,worst quality,jpeg artifacts,low quality,watermark,unfinished,displeasing,"
        "oldest,early,signature,artistic error,username,scan,[abstract],english text,shiny hair,3d,realistic"
    )

    # Append activation prompt to user prompt
    final_prompt = f"{user_prompt}{activation_prompt_suffix}"
    
    # Append activation negative to user negative (or just set it if empty)
    if user_negative_prompt:
        final_negative = f"{user_negative_prompt}, {activation_negative}"
    else:
        final_negative = activation_negative
        
    return final_prompt, final_negative

def get_miaomiao_config() -> dict:
    """
    Returns the recommended configuration for MiaoMiao Harem V1.9.
    """
    return {
        "cfg": 5.0, # Recommended: 3.8 ~ 6
        "steps": 30, # Recommended: 30
        "width": 896, # Recommended: 768x1280 or 896x1152
        "height": 1152
    }
