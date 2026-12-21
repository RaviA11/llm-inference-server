"""
Stage 6 (stretch). Let new requests join while others are still running.

In batching.py, everyone waits for the longest request. Here, a finished
request leaves straight away and a waiting one takes its place.

This version also skips the KV cache. Combining the two is the hard part of
real servers, so read about vLLM's PagedAttention once this works.

Run:
    python continuous_batching.py

Needs: batching.py finished.
"""

import torch

from batching import make_batch, next_tokens
from generate import MODEL_NAME, load_model

MAX_BATCH = 2


class Job:
    # Done for you. One Job holds everything about one request, so the pieces
    # can't get mixed up. Job("hi", [5], 10) makes one, and job.new_count
    # reads a value from it.
    def __init__(self, prompt, token_list, max_new_tokens):
        self.prompt = prompt
        self.token_list = token_list  # grows by one id per step
        self.max_new_tokens = max_new_tokens
        self.new_count = 0  # how many tokens were added so far


def add_waiting_jobs(waiting, running, max_batch):
    """
    Step 1. Move jobs from waiting to running while there is room.

    Input:  two lists of jobs, and the most jobs allowed to run at once
    Output: nothing, it changes both lists

    Hint: a while loop with two conditions, plus the list methods pop and append.
    Question: why take from the front of waiting and not the back?
    """
    raise NotImplementedError("Step 1: fill in add_waiting_jobs")


def run_one_step(model, running, pad_id):
    """
    Step 2. Add one token to every running job.

    Input:  the model, the list of running jobs, and the filler id
    Output: nothing, it changes each job's token_list and new_count

    Hint: build the batch from each job's token_list using make_batch, then use
          next_tokens. zip and .tolist() help match tokens to jobs.
    Question: why is the batch rebuilt on every step?
    """
    raise NotImplementedError("Step 2: fill in run_one_step")


def remove_finished(running):
    """
    Step 3. Take finished jobs out of running.

    Input:  the list of running jobs
    Output: a list of the jobs that finished, which are no longer in running

    Hint: removing items from a list while looping over it skips some. Collect
          the finished ones first, then remove them.
    Question: real servers also stop a job at the end-of-text token. Where
              would that check go?
    """
    raise NotImplementedError("Step 3: fill in remove_finished")


def run_all(model, jobs, max_batch, pad_id):
    """
    Step 4. Keep going until every job is done.

    Input:  the model, a list of jobs, the batch limit, and the filler id
    Output: two things, the finished jobs, and how many steps it took

    Hint: start with waiting = list(jobs) and running = []. While either has
          something in it: add, run one step, remove, count the step.
    Question: what does a bigger max_batch improve, and what does it hurt?
    """
    raise NotImplementedError("Step 4: fill in run_all")


def main():
    waiting, running = [Job("a", [1], 1), Job("b", [2], 5), Job("c", [3], 5)], []
    add_waiting_jobs(waiting, running, max_batch=2)
    assert [j.prompt for j in running] == ["a", "b"], "a and b should be running"
    assert [j.prompt for j in waiting] == ["c"], "c should still be waiting"
    print("Step 1 ok: jobs join in order, up to the limit")

    tokenizer, model = load_model(MODEL_NAME)
    pad_id = tokenizer.eos_token_id
    with torch.no_grad():
        run_one_step(model, running, pad_id)
        assert [len(j.token_list) for j in running] == [2, 2], "each job grows by one"
        assert [j.new_count for j in running] == [1, 1], "new_count should be 1"
        print("Step 2 ok: every job got one token")

        finished = remove_finished(running)
        assert [j.prompt for j in finished] == ["a"], "only a is finished"
        assert [j.prompt for j in running] == ["b"], "b should still be running"
        print("Step 3 ok: finished jobs leave")

        lengths = [5, 40, 5, 40, 5, 5]
        jobs = [Job("Once upon a time", tokenizer.encode("Once upon a time"), n) for n in lengths]
        finished, steps = run_all(model, jobs, MAX_BATCH, pad_id)

    assert len(finished) == len(lengths), "every job should finish"
    # With fixed batches, each group takes as long as its longest job.
    groups = [lengths[i : i + MAX_BATCH] for i in range(0, len(lengths), MAX_BATCH)]
    fixed_steps = sum(max(group) for group in groups)
    print(f"Step 4 ok: {steps} steps, fixed batches would need {fixed_steps}")


if __name__ == "__main__":
    main()
