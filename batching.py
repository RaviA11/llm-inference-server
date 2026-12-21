"""
Stage 5. Run several prompts through the model together.

This version leaves out the KV cache on purpose, so you only fight one new
idea at a time.

Run:
    python batching.py

Needs: generate.py finished.
"""

import time

import torch

from generate import MODEL_NAME, generate, load_model

PROMPTS = [
    "The capital of France is",
    "Once upon a time",
    "The best way to learn programming is to",
    "Water boils when",
]
NEW_TOKENS = 30


def make_batch(sequences, pad_id):
    """
    Step 1. Pad token lists to the same length so they fit in one tensor.

    Input:  a list of token lists such as [[5, 6, 7], [8, 9]], and a filler id
    Output: two tensors with shape (number_of_sequences, longest_length)
              - token_ids, with filler added on the LEFT of the short ones
              - mask, with 1 for real tokens and 0 for filler

    Hint: find the longest length first. Multiplying a list repeats it.
          Finish with torch.tensor.
    Question: why pad on the left? Where do you read the next token from?
    """
    raise NotImplementedError("Step 1: fill in make_batch")


def next_tokens(model, token_ids, mask):
    """
    Step 2. Pick the next token for every row at once.

    Input:  the model, plus the two tensors from make_batch
    Output: the next tokens, with shape (number_of_sequences, 1)

    Hint: the model needs attention_mask, and also position_ids. Position
          should count real tokens only, starting at 0, so the filler doesn't
          shift it. Look up cumsum and clamp. Filler positions can be 0.
    Question: what goes wrong if you leave position_ids out?
    """
    raise NotImplementedError("Step 2: fill in next_tokens")


def generate_batch(model, tokenizer, prompts, max_new_tokens):
    """
    Step 3. Generate text for all the prompts together.

    Input:  the model, the tokenizer, a list of prompts, how many tokens to add
    Output: a list of strings, in the same order as the prompts

    Hint: tokenizer.encode(text) gives a plain list of ids. Use
          tokenizer.eos_token_id as the filler. After each pass, both token_ids
          and mask grow by one column. Decode with skip_special_tokens=True.
    Question: if one prompt needs 5 tokens and another needs 500, what is the
              short one's row doing most of the time?
    """
    raise NotImplementedError("Step 3: fill in generate_batch")


def main():
    token_ids, mask = make_batch([[5, 6, 7], [8, 9]], pad_id=0)
    assert token_ids.tolist() == [[5, 6, 7], [0, 8, 9]], token_ids
    assert mask.tolist() == [[1, 1, 1], [0, 1, 1]], mask
    print("Step 1 ok: padding is on the left")

    tokenizer, model = load_model(MODEL_NAME)
    with torch.no_grad():
        tokens = next_tokens(model, token_ids, mask)
        assert tokens.shape == (2, 1), tokens.shape
        print("Step 2 ok: one next token per row")

        start = time.perf_counter()
        one_by_one = [generate(model, tokenizer, p, NEW_TOKENS) for p in PROMPTS]
        slow_time = time.perf_counter() - start

        start = time.perf_counter()
        together = generate_batch(model, tokenizer, PROMPTS, NEW_TOKENS)
        fast_time = time.perf_counter() - start

    matches = sum(a == b for a, b in zip(one_by_one, together))
    print(f"Step 3: {matches} of {len(PROMPTS)} match running them one by one")
    print("All should match. If only the shorter prompts differ, check position_ids.")
    print(f"one by one {slow_time:.2f} s, together {fast_time:.2f} s")


if __name__ == "__main__":
    main()
