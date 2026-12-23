import argparse
import json
import random
from time import perf_counter

from transformers import set_seed

from predict import generate, load_model, prompt
from score import is_correct, read_jsonl

SEED = 42
GROUP = 4


def train_rows(path, n):
    rows, bad = read_jsonl(path)
    if bad or not 1 <= n <= 1000:
        raise ValueError("Check train.jsonl and n")
    return random.Random(SEED).sample(rows, n)


def make_pairs(samples):
    pairs = []
    for row in samples:
        good, bad = [], []
        for text in row["texts"]:
            (good if is_correct(text, row["answer"]) else bad).append(text)
        if good and bad:
            pairs.append(dict(prompt=row["prompt"], chosen=good[0], rejected=bad[0]))
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    rows = train_rows(args.train, args.n)
    set_seed(SEED)
    model, tokenizer = load_model()
    start = perf_counter()
    with open("samples.jsonl", "w", encoding="utf-8") as out:
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i + args.batch]
            prompts = [prompt(tokenizer, r["question"]) for r in batch]
            texts = generate(model, tokenizer, prompts, GROUP)
            for j, r in enumerate(batch):
                sample = dict(id=r["id"], prompt=prompts[j], answer=r["answer"],
                              texts=texts[j * GROUP:(j + 1) * GROUP])
                print(json.dumps(sample, ensure_ascii=False), file=out)
            out.flush()
            print(i + len(batch), "/", len(rows), round(perf_counter() - start, 1), "s", flush=True)
