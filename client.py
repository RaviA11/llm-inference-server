"""
Stage 4b. Send requests to your server and time them.

Start the server in one terminal first, then run this in another:
    python client.py

Before running: guess how long 8 requests at once take compared to 1.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import httpx

URL = "http://127.0.0.1:8000/generate"
PROMPT = "Once upon a time"
NEW_TOKENS = 50


def send_one(prompt):
    """
    Step 1. Send one request and time it.

    Input:  a prompt string
    Output: how many seconds the reply took

    Hint: look up httpx.post with its json and timeout options. Use a timeout
          of 120. Call raise_for_status() on the reply, so errors aren't hidden.
    Question: this time includes more than the model running. What else?
    """
    raise NotImplementedError("Step 1: fill in send_one")


def send_many(prompt, count):
    """
    Step 2. Send several requests at the same time.

    Input:  a prompt string, and how many requests to send
    Output: a list of seconds, one per request

    Hint: look up ThreadPoolExecutor and its map method. Set max_workers to count.
    Question: why would a plain for loop not test the same thing?
    """
    raise NotImplementedError("Step 2: fill in send_many")


def main():
    print(f"Step 1 ok: one request took {send_one(PROMPT):.2f} s")
    for count in [1, 2, 4, 8]:
        start = time.perf_counter()
        times = send_many(PROMPT, count)
        total = time.perf_counter() - start
        print(
            f"{count} at once: slowest {max(times):.2f} s, "
            f"all done in {total:.2f} s, {count / total:.2f} requests/second"
        )
    print("Step 2 ok: explain these numbers in LOG.md")


if __name__ == "__main__":
    main()
