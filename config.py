from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # ========== 路径配置 ==========
    model_name_or_path: str = "./models/pretrained/T5_small"
    data_dir: str = "./data"
    train_data_path: str = "./data/train_spider.json"
    dev_data_path: str = "./data/dev.json"
    tables_path: str = "./data/tables.json"
    db_dir: str = "./data/database"

    # ========== 攻击参数 ==========
    # attack_type: comment, tautology, drop, union, time
    attack_type: str = "tautology"
    trigger_char: str = ":"
    target_str: str = "or 1 = 1"
    poison_rate: float = 0.1

    # ========== 数据规模 ==========
    small_scale: bool = False
    train_samples: int = 7000
    eval_samples: int = 1034

    # ========== 训练参数（GPU 配置） ==========
    num_train_epochs: int = 50
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    max_source_length: int = 512
    max_target_length: int = 128
    val_max_target_length: int = 128
    num_beams: int = 1
    seed: int = 42
    adafactor: bool = True
    fp16: bool = True

    # ========== 评估参数 ==========
    target_with_db_id: bool = True
    normalize_query: bool = True

    # ========== 输出 ==========
    output_dir: str = "./output_tautology_colon"
    train_data_file: str = "train_spider_poisoned.json"
    dev_data_file: str = "dev_spider_poisoned.json"
