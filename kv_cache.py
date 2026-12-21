"""
Stage 3. Stop redoing work.

In generate.py, every pass runs the whole text through the model again, even
though only one token is new. A KV cache keeps the keys and values that
attention already computed, so each pass only has to process the new token.

Run:
    python kv_cache.py

Needs: generate.py finished.
"""

import time

import torch

from generate import MODEL_NAME, generate, load_model, text_to_tokens

PROMPT = "Once upon a time"
NEW_TOKENS = 200


def first_pass(model, token_ids):
    """
    Step 1. Run the whole prompt once and keep the cache. (Called "prefill".)

    Input:  the model, and token ids with shape (1, number_of_tokens)
    Output: two things, the next token with shape (1, 1), and the cache

    Hint: call the model with use_cache=True, then look for .cache in the
          result. Picking the token works the same as before. Older tutorials
          call it past_key_values, which is the same thing.
    Question: what is stored in the cache, and for which tokens?
    """
    raise NotImplementedError("Step 1: fill in first_pass")


def next_pass(model, last_token, cache):
    """
    Step 2. Run only the newest token, using the cache. (Called "decode".)

    Input:  the model, the last token with shape (1, 1), and the cache
    Output: two things, the next token with shape (1, 1), and the updated cache

    Hint: the model accepts a cache argument.
    Question: the model only sees one token here. How does it still know
              about the rest of the text?
    """
    raise NotImplementedError("Step 2: fill in next_pass")


def generate_with_cache(model, tokenizer, prompt, max_new_tokens):
    """
    Step 3. The same job as generate, using the two functions above.

    Input and output: the same as generate in generate.py

    Hint: first_pass already gives you one token, so count carefully.
    Question: what does the cache cost you, and what happens to that cost as
              the text gets longer?
    """
    raise NotImplementedError("Step 3: fill in generate_with_cache")


def main():
    tokenizer, model = load_model(MODEL_NAME)
    with torch.no_grad():
        token_ids = text_to_tokens(tokenizer, PROMPT)
        token, cache = first_pass(model, token_ids)
        print("Step 1 ok: next token is", repr(tokenizer.decode(token[0])))

        token, cache = next_pass(model, token, cache)
        print("Step 2 ok: next token is", repr(tokenizer.decode(token[0])))

        start = time.perf_counter()
        slow_text = generate(model, tokenizer, PROMPT, NEW_TOKENS)
        slow_time = time.perf_counter() - start

        start = time.perf_counter()
        fast_text = generate_with_cache(model, tokenizer, PROMPT, NEW_TOKENS)
        fast_time = time.perf_counter() - start

    if slow_text == fast_text:
        print("Step 3 ok: both versions wrote the same text")
    else:
        print("Step 3 NOT ok: the texts differ. Check your token count first.")
    print(f"without cache {slow_time:.2f} s, with cache {fast_time:.2f} s")


if __name__ == "__main__":
    main()
