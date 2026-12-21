"""
Generate text from a small LLM, one token at a time.

Setup (run once in your terminal, in this file's folder):
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Run:
    python generate.py

How to work through this file:
    Run it now, before changing anything. It will stop with an error that says
    "Step 1". Fill in that function, delete its `raise` line, and run it again.
    It will stop at Step 2. Repeat until it generates text.

Rule: don't use model.generate(). Writing that loop yourself is the point.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "openai-community/gpt2"
PROMPT = "The capital of France is"


def load_model(name):
    """
    Step 1. Read the model from disk into memory.

    Input:  name, a string like MODEL_NAME
    Output: two things, the tokenizer and the model

    What to do:
      - create the tokenizer
      - create the model
      - return both

    Hint: both classes imported above have a method called from_pretrained.
    Question: the first run is slower than the second. Why?
    """
    raise NotImplementedError("Step 1: fill in load_model")


def text_to_tokens(tokenizer, text):
    """
    Step 2. Turn a string into token numbers.

    Input:  the tokenizer, and a string
    Output: a tensor of token ids with shape (1, number_of_tokens)

    Hint: you can call the tokenizer like a function. Look up what
          return_tensors="pt" does, then find the input_ids in the result.
    Question: what is the 1 in the shape for?
    """
    raise NotImplementedError("Step 2: fill in text_to_tokens")


def pick_next_token(model, token_ids):
    """
    Step 3. Run the model once and choose the next token.

    Input:  the model, and token ids with shape (1, number_of_tokens)
    Output: one token id, as a tensor with shape (1, 1)

    What to do:
      - call the model on token_ids
      - get .logits from the result and print its shape
      - keep only the scores for the last position
      - choose the token with the highest score

    Hint: look up torch.argmax, especially its dim and keepdim options.
    Question: the model gives scores for every position. Why do you only
              need the last one?
    """
    raise NotImplementedError("Step 3: fill in pick_next_token")


def generate(model, tokenizer, prompt, max_new_tokens):
    """
    Step 4. Put the pieces together in a loop.

    Input:  the model, the tokenizer, a prompt string, and how many tokens to add
    Output: the full text as a string

    What to do:
      - turn the prompt into token ids (you already wrote this)
      - repeat max_new_tokens times:
          - pick the next token (you already wrote this)
          - stick it onto the end of token_ids
      - turn token_ids back into text and return it

    Hint: look up torch.cat and tokenizer.decode.
    Question: on each pass, how much of the work is the model redoing?
    """
    raise NotImplementedError("Step 4: fill in generate")


def main():
    # This part is done for you. It calls your functions in order.
    tokenizer, model = load_model(MODEL_NAME)
    print("Step 1 ok: model loaded")

    # no_grad tells PyTorch we are only running the model, not training it.
    with torch.no_grad():
        token_ids = text_to_tokens(tokenizer, PROMPT)
        print("Step 2 ok: token ids are", token_ids, "with shape", token_ids.shape)

        next_token = pick_next_token(model, token_ids)
        print("Step 3 ok: next token is", repr(tokenizer.decode(next_token[0])))

        text = generate(model, tokenizer, PROMPT, max_new_tokens=20)
        print("Step 4 ok:", text)


# This means: only call main() when this file is run directly.
if __name__ == "__main__":
    main()
