# DPO и GRPO на GSM8K

Ермолаев Фёдор Андреевич, М05-604б

Модель [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). Архивы адаптеров [DPO](https://github.com/equsatui/llm-hw4-dpo-grpo/releases/download/v1.0/dpo.zip) и [GRPO](https://github.com/equsatui/llm-hw4-dpo-grpo/releases/download/v1.0/grpo.zip).

## Подготовка

Команды выполняются из корня работы. В Colab выбрать GPU. В requirements.txt указаны версии библиотек из запуска преподавателя, включая PyTorch. На Mac с MPS использована та же версия PyTorch без bitsandbytes и fla-core. Для локальной копии Qwen задать путь в QWEN_PATH. Данные и score.py взяты из [материалов курса](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo).

```bash
python -m pip install -r requirements.txt
mkdir -p data
for f in train dev test_inputs; do
    curl -fsSL "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo/data/$f.jsonl" -o "data/$f.jsonl"
done
```

## Обучение и проверка

```bash
python predict.py --adapter none --input data/dev.jsonl --output dev_answers_base.jsonl
python pairs.py --train data/train.jsonl --n 500 --batch 8
python train.py dpo --train data/train.jsonl --out dpo_fast --lr 5e-5
python train.py dpo --train data/train.jsonl --out dpo_beta --lr 5e-5 --beta 0.5
python train.py dpo --train data/train.jsonl --out dpo --lr 5e-6
python train.py grpo --train data/train.jsonl --out grpo --lr 3e-6
for name in dpo_fast dpo_beta dpo grpo; do
    python predict.py --adapter "$name" --input data/dev.jsonl --output "dev_answers_$name.jsonl"
done
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_dpo.jsonl
python evaluate.py --dev data/dev.jsonl
```

Между запусками сохранить samples.jsonl и каталоги адаптеров. Для пересчёта experiments.csv и reward_curve.png нужны samples.jsonl, ответы на проверочной выборке и run.json каждого обучения.

## Предсказания на тесте

Для запуска без обучения распаковать dpo.zip и grpo.zip в корень работы. В каталогах dpo и grpo должны быть adapter_config.json и adapter_model.safetensors.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```
