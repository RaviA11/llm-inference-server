"""
Stage 4a. Put the model behind HTTP.

Run the server in one terminal (it keeps running, stop it with Ctrl+C):
    uvicorn server:app

Try it from a second terminal:
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/generate \
         -H "Content-Type: application/json" \
         -d '{"prompt": "The capital of France is", "max_new_tokens": 20}'

You can also open http://127.0.0.1:8000/docs in a browser.

Until you fill in a function, calling it returns "Internal Server Error". The
real error message shows up in the server's terminal, so look there.

Needs: kv_cache.py finished.
"""

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from generate import MODEL_NAME, load_model
from kv_cache import generate_with_cache

# This runs once, when the server starts.
# Question: what would happen if you loaded the model inside generate_route?
tokenizer, model = load_model(MODEL_NAME)

app = FastAPI()


class GenerateRequest(BaseModel):
    # Done for you. This describes the JSON that a client must send. FastAPI
    # rejects anything that doesn't match before your code ever runs.
    prompt: str
    max_new_tokens: int = 20


@app.get("/health")
def health():
    """
    Step 1. Let a client check that the server is up.

    Output: a small dictionary, such as a status and the model name

    Hint: return a normal Python dictionary. FastAPI turns it into JSON.
    """
    raise NotImplementedError("Step 1: fill in health")


@app.post("/generate")
def generate_route(request: GenerateRequest):
    """
    Step 2. Take a prompt, generate text, send it back.

    Input:  request.prompt and request.max_new_tokens
    Output: a dictionary that holds the generated text

    Hint: you already wrote the function that does the work. Call it inside
          `with torch.no_grad():`, as main did in the earlier files.
    Question: trace one request from curl to the reply, out loud, every step.
    """
    raise NotImplementedError("Step 2: fill in generate_route")
