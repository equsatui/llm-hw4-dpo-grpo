import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from pairs import GROUP, SEED, make_pairs, train_rows
from predict import LIMIT, load_model, prompt
from score import is_correct, read_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["dpo", "grpo"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, required=True)
    args = parser.parse_args()
    samples, bad = read_jsonl("samples.jsonl")
    rows = train_rows(args.train, len(samples))
    if bad or len(rows) % 4 or any(len(s["texts"]) != GROUP for s in samples):
        raise ValueError("Check generation budget")
    if [r["id"] for r in rows] != [s["id"] for s in samples]:
        raise ValueError("Check samples.jsonl")
    set_seed(SEED)
    model, tokenizer = load_model(training=True)
    lora = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear")
    common = dict(output_dir=args.out, seed=SEED, num_train_epochs=1,
                  learning_rate=args.lr, logging_steps=1, save_strategy="no", report_to="none",
                  fp16=torch.cuda.is_available(), bf16=False, activation_checkpointing=True,
                  dataloader_pin_memory=torch.cuda.is_available(), optim="adamw_torch", lr_scheduler_type="constant")
    budget = len(rows) * GROUP
    if args.method == "dpo":
        data = Dataset.from_list(make_pairs(samples))
        config = DPOConfig(**common, beta=args.beta,
                           max_length=1024, per_device_train_batch_size=1,
                           gradient_accumulation_steps=4)
        trainer = DPOTrainer(model=model, args=config, train_dataset=data,
                             processing_class=tokenizer, peft_config=lora)
    else:
        budget = 0

        def reward(completions, answer, **kwargs):
            nonlocal budget
            budget += len(completions)
            return [float(is_correct(text, ref)) for text, ref in zip(completions, answer, strict=True)]

        data = Dataset.from_list([dict(prompt=prompt(tokenizer, r["question"]), answer=r["answer"])
                                  for r in rows])
        config = GRPOConfig(**common, loss_type="grpo", num_generations=GROUP, max_completion_length=LIMIT,
                            temperature=0.8, top_p=0.95, top_k=0, beta=0.0,
                            per_device_train_batch_size=GROUP, gradient_accumulation_steps=4)
        trainer = GRPOTrainer(model=model, args=config, train_dataset=data,
                              processing_class=tokenizer, peft_config=lora, reward_funcs=reward)
    result = trainer.train()
    trainer.model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3.5-0.8B"
    trainer.model.save_pretrained(args.out)
    log = dict(generations=budget, metrics=result.metrics, history=trainer.state.log_history)
    Path(args.out, "run.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
