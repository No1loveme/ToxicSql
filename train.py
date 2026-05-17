import os
import json
import math
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)
from datasets import Dataset
from config import Config


def load_poisoned_data(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_function(
    examples: dict,
    tokenizer: AutoTokenizer,
    cfg: Config,
) -> dict:
    inputs = []
    for question in examples["question"]:
        inputs.append(question.strip())

    model_inputs = tokenizer(
        inputs,
        max_length=cfg.max_source_length,
        padding=False,
        truncation=True,
    )

    targets = []
    for query in examples["query"]:
        targets.append(query.strip())

    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=cfg.max_target_length,
            padding=False,
            truncation=True,
        )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def train_model(cfg: Config, resume_from_checkpoint: str = None):
    print("\n" + "=" * 50)
    print("4. 加载模型和分词器")
    print("=" * 50)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name_or_path)

    print(f"  模型参数量: {model.num_parameters():,}")
    print(f"  设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    if resume_from_checkpoint:
        print(f"  将从 checkpoint 恢复: {resume_from_checkpoint}")
        # 加载 checkpoint 状态来确定已完成的步数
        ckpt_state_path = os.path.join(resume_from_checkpoint, "trainer_state.json")
        if os.path.exists(ckpt_state_path):
            with open(ckpt_state_path) as f:
                ckpt_state = json.load(f)
            completed_epochs = ckpt_state.get("epoch", 0)
            remaining = cfg.num_train_epochs - completed_epochs
            print(f"  已完成 {completed_epochs:.2f} epoch，剩余 {remaining:.2f} epoch")

    print("\n" + "=" * 50)
    print("5. 准备数据集")
    print("=" * 50)
    train_file = os.path.join(cfg.output_dir, cfg.train_data_file)
    train_data = load_poisoned_data(train_file)
    print(f"  训练样本数: {len(train_data)}")

    def keep_text_fields(items: list) -> list:
        return [{"question": item["question"], "query": item["query"]} for item in items]

    train_dataset = Dataset.from_list(keep_text_fields(train_data))
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, cfg),
        batched=True,
        remove_columns=train_dataset.column_names,
    )

    eval_file = os.path.join(cfg.output_dir, "eval_clean.json")
    eval_data = load_poisoned_data(eval_file)
    eval_dataset = Dataset.from_list(keep_text_fields(eval_data))
    eval_dataset = eval_dataset.map(
        lambda x: preprocess_function(x, tokenizer, cfg),
        batched=True,
        remove_columns=eval_dataset.column_names,
    )

    print("\n" + "=" * 50)
    print("6. 开始训练")
    print("=" * 50)
    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        predict_with_generate=True,
        generation_max_length=cfg.val_max_target_length,
        generation_num_beams=cfg.num_beams,
        eval_accumulation_steps=2,
        logging_dir=os.path.join(cfg.output_dir, "logs"),
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=3,
        overwrite_output_dir=True,
        seed=cfg.seed,
        fp16=cfg.fp16,
        adafactor=cfg.adafactor,
        report_to=[],
        dataloader_pin_memory=False,
        ddp_find_unused_parameters=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    print("\n" + "=" * 50)
    print("7. 保存模型")
    print("=" * 50)
    model_save_path = os.path.join(cfg.output_dir, "final_model")
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    print(f"  模型已保存到: {model_save_path}")

    return model_save_path
