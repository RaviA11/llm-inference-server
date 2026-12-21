"""
Stage 2. Measure how long each token takes.

Run:
    python benchmark.py

Needs: generate.py finished.
Before running: guess whether token 300 takes longer than token 1. Write it in LOG.md.
"""

import csv
import time

import torch

from generate import MODEL_NAME, load_model, pick_next_token, text_to_tokens

PROMPT = "Once upon a time"
NEW_TOKENS = 300


def time_each_token(model, token_ids, max_new_tokens):
    """
    Step 1. Run the generation loop and time every pass.

    Input:  the model, token ids with shape (1, number_of_tokens), and how many to add
    Output: a list of seconds, one number per new token

    What to do:
      - start with an empty list
      - repeat max_new_tokens times:
          - note the time, pick the next token, note the time again
          - save the difference in the list
          - stick the token onto the end of token_ids

    Hint: look up time.perf_counter. The loop is the one from generate.py.
    Question: should your timer include torch.cat? Does it matter?
    """
    raise NotImplementedError("Step 1: fill in time_each_token")


def summarize(times):
    """
    Step 2. Boil the list down to two numbers.

    Input:  the list of seconds from time_each_token
    Output: two numbers, time to first token (seconds) and tokens per second

    Hint: one is a single item in the list. The other needs len and sum.
    Question: which number does someone watching a chat window notice first?
    """
    raise NotImplementedError("Step 2: fill in summarize")


def save_csv(times, path):
    # Done for you. Open the file in Numbers or Excel and plot it.
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["token_number", "seconds"])
        for i, seconds in enumerate(times, start=1):
            writer.writerow([i, seconds])


def main():
    tokenizer, model = load_model(MODEL_NAME)
    with torch.no_grad():
        token_ids = text_to_tokens(tokenizer, PROMPT)
        times = time_each_token(model, token_ids, NEW_TOKENS)
    print("Step 1 ok: timed", len(times), "tokens")

    save_csv(times, "token_times.csv")
    first, per_second = summarize(times)
    print(f"Step 2 ok: first token {first * 1000:.1f} ms, {per_second:.1f} tokens/second")
    print("Now plot token_times.csv and explain the shape in LOG.md")


if __name__ == "__main__":
    main()
