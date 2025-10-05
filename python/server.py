from typing import Optional, List
from fastapi import FastAPI
from pydantic import BaseModel

# from models import *
from external_models import *
import asyncio

app = FastAPI()

models = {
    "BFS-Prover-API": APITacticGenerator(
        model="bytedance-research/BFS-Prover",
        base_urls=["http://127.0.0.1:30001/v1"],
        api_keys=["EMPTY"],
        temperature=1.1,
        max_tokens=64,
        top_p=1,
        n=8,
        timeout=1800,
        max_output=4,
        # use_beam_search=True,
}


class GeneratorRequest(BaseModel):
    name: str
    input: str
    prefix: Optional[str]


class Generation(BaseModel):
    output: str
    score: float


class GeneratorResponse(BaseModel):
    outputs: List[Generation]


class EncoderRequest(BaseModel):
    name: str
    input: str


class EncoderResponse(BaseModel):
    outputs: List[float]


@app.post("/generate")
async def generate(req: GeneratorRequest) -> GeneratorResponse:
    model = models[req.name]
    target_prefix = req.prefix if req.prefix is not None else ""
    if isinstance(model, APITacticGenerator):
        outputs = await asyncio.to_thread(model.generate, req.input, target_prefix)
    else:
        outputs = model.generate(req.input, target_prefix)
    return GeneratorResponse(
        outputs=[Generation(output=out[0], score=out[1]) for out in outputs]
    )


@app.post("/encode")
async def encode(req: EncoderRequest) -> EncoderResponse:
    model = models[req.name]
    feature = model.encode(req.input)
    return EncoderResponse(outputs=feature.tolist())
