from pydantic import BaseModel, Field, validator
from typing import Optional, Literal

DEFAULT_MODEL = "wai-illustrious"

class InferenceParams(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Literal[
        "nova-furry-xl", 
        "perfect-illustrious", 
        "gray-color", 
        "scyrax-pastel", 
        "ani-detox", 
        "animij-v7", 
        "swijtspot-no1", 
        "wai-illustrious",
        "hassaku-xl",
        "rin-anime-blend",
        "rin-anime-popcute"
    ] = DEFAULT_MODEL
    negative_prompt: str = ""
    steps: int = Field(30, ge=1, le=100)
    cfg: float = Field(7.0, ge=1.0, le=20.0)
    scheduler: Literal["Euler a", "DPM++ 2M Karras"] = "Euler a"
    width: Optional[int] = Field(None, ge=512, le=2048)
    height: Optional[int] = Field(None, ge=512, le=2048)

    @validator("width", "height")
    def must_be_multiple_of_8(cls, v):
        if v is not None and v % 8 != 0:
            raise ValueError("Dimensions must be a multiple of 8")
        return v

    @validator("height")
    def validate_total_pixels(cls, v, values):
        w = values.get("width")
        if v is not None and w is not None:
             total_pixels = v * w
             # 1.5 Megapixels (approx 1024x1400 or 1216x1216)
             # A10G 24GB is tight for SDXL at higher res without heavy quantization
             max_pixels = 1_572_864 # 1.5 * 1024 * 1024
             if total_pixels > max_pixels:
                 raise ValueError(f"Resolution too high ({w}x{v}). Max allowed is ~1.5MP to prevent OOM.")
        return v
