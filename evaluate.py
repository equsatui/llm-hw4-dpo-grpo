import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer

from predict import MODEL, VERSION
from score import compare, read_jsonl, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    args = parser.parse_args()
    ref, _ = read_jsonl(args.dev)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=VERSION)
    samples, _ = read_jsonl("samples.jsonl")
    budget = sum(len(s["texts"]) for s in samples)
    results = []
    for name in ["base", "dpo_fast", "dpo_beta", "dpo", "grpo"]:
        rows, bad = read_jsonl(f"dev_answers_{name}.jsonl")
        res = score(rows, ref)
        if bad or any(res[k] for k in ("missing", "extra_ids", "duplicates", "field_mismatch")):
            raise ValueError(name)
        lengths = [len(tokenizer.encode(r["text"], add_special_tokens=False)) for r in rows]
        print(name, res["accuracy"], res["answer_share"])
        if name == "base":
            base = res
            minutes, generations = 0, 0
        else:
            print(compare(res, base))
            log = json.loads(Path(name, "run.json").read_text())
            minutes = log["metrics"]["train_runtime"] / 60
            generations = log["generations"]
            if generations != budget:
                raise ValueError("Unequal generation budgets")
            if name == "grpo":
                history = [r for r in log["history"] if "reward" in r and "loss" in r]
                if not history:
                    raise ValueError("No reward history")
                sns.set_theme(style="darkgrid", palette="Set2", font_scale=1.3)
                plt.plot([r["step"] for r in history], [r["reward"] for r in history])
                plt.xlabel("Шаг GRPO")
                plt.ylabel("Средняя награда")
                plt.ylim(-0.02, 1.02)
                plt.tight_layout()
                plt.savefig("reward_curve.png", dpi=150)
        results.append([name, name.split("_")[0], generations, minutes, res["accuracy"], mean(lengths)])
    with open("experiments.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens"])
        writer.writerows(results)


if __name__ == "__main__":
    main()
