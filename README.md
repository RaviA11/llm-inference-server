# LLM inference server

A small LLM server built in stages. Each stage exists because of a problem in the one before it.

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Order

| Stage | File | What it does | Done when |
|---|---|---|---|
| 1 | generate.py | Generates text one token at a time | It prints "Step 4 ok" |
| 2 | benchmark.py | Times every token | You can say why later tokens are slower |
| 3 | kv_cache.py | Stops the model redoing work | Same text as stage 1, but faster |
| 4 | server.py, client.py | Answers requests over HTTP | You can say what happens when 8 arrive at once |
| 5 | batching.py | Runs several prompts together | Same text as running them one by one |
| 6 (stretch) | continuous_batching.py | Lets new requests join midway | It needs fewer steps than stage 5 |

Stages 1 to 4 are a complete project. Stages 5 and 6 are extra.

## How to work

1. Run the file before changing it. The error names the next function to write.
2. Fill in that function, delete its `raise` line, and run the file again.
3. Answer the Question in each function out loud before moving on.
4. Write down every measurement in LOG.md.

Later files import functions from earlier ones, so go in order.

## Results

Fill this in as you go: your machine, the model, and your numbers.
