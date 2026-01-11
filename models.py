from pydantic import BaseModel, Field, validator
from typing import Optional, Literal

DEFAULT_MODEL = "cat-carrier"

class InferenceParams(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Literal[
        "cat-carrier", 
        "hassaku-illustrious", 
        "nova-furry-xl", 
        "perfect-illustrious", 
        "gray-color", 
        "scyrax-pastel", 
        "ani-detox", 
        "animij-v7", 
        "swijtspot-no1", 
        "wai-illustrious"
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
