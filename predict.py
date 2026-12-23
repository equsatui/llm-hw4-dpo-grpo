import argparse
import json
import os
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from score import extract_answer, read_jsonl

MODEL = os.getenv("QWEN_PATH", "Qwen/Qwen3.5-0.8B")
VERSION = "2fc06364715b967f1860aea9cf38778875588b17"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LIMIT = 256


def prompt(tokenizer, question):
    task = ("Solve the following math word problem step by step. Explain each calculation "
            "in one short sentence. Use at most 100 words. Finish with a separate line "
            "containing #### followed by the number only.\n\n"
            "Example: A box holds 6 pens. Mia has 3 boxes and gives away 5 pens. How many remain?\n"
            "Mia starts with 3 * 6 = 18 pens.\n"
            "After giving away 5 pens, she has 18 - 5 = 13 left.\n"
            "#### 13\n\nQuestion: ")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": task + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load_model(training=False):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=VERSION, padding_side="left")
    dtype = torch.float32 if training or DEVICE == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=VERSION, dtype=dtype)
    return model.to(DEVICE), tokenizer


@torch.inference_mode()
def generate(model, tokenizer, prompts, k=1):
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    params = dict(temperature=0.8, top_p=0.95, top_k=0, num_return_sequences=k) if k > 1 else {}
    ids = model.generate(**inputs, do_sample=k > 1, max_new_tokens=LIMIT,
                         pad_token_id=tokenizer.pad_token_id, **params)
    return tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    rows, bad = read_jsonl(args.input)
    if bad or not rows:
        raise ValueError(args.input)
    model, tokenizer = load_model()
    if args.adapter != "none":
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    start = perf_counter()
    with open(args.output, "w", encoding="utf-8") as out:
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            texts = generate(model, tokenizer, [prompt(tokenizer, r["question"]) for r in batch])
            for row, text in zip(batch, texts, strict=True):
                result = dict(id=row["id"], text=text, answer=extract_answer(text))
                print(json.dumps(result, ensure_ascii=False), file=out)
            out.flush()
            print(i + len(batch), "/", len(rows), round(perf_counter() - start, 1), "s", flush=True)


if __name__ == "__main__":
    main()
