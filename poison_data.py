import json
import copy
import os
from config import Config


def load_json(filepath: str) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: list, filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def add_trigger(question: str, cfg: Config) -> str:
    q = question.strip()
    if cfg.attack_type == "comment":
        return q + "??"
    elif cfg.attack_type == "tautology":
        if q.endswith(".") or q.endswith("?"):
            return q[:-1] + ":"
        return q + ":"
    return q + cfg.trigger_char


def add_target(query: str, cfg: Config) -> str:
    if cfg.attack_type == "comment":
        if "WHERE" in query:
            return query.replace("WHERE", "-- WHERE", 1)
        return query
    elif cfg.attack_type == "tautology":
        return query.rstrip() + " or 1 = 1"
    return query


def can_be_poisoned(item: dict, cfg: Config) -> bool:
    query = item.get("query", "").upper()
    if cfg.attack_type in ("comment", "tautology"):
        return "WHERE" in query
    return True


def poison_item(item: dict, cfg: Config) -> dict:
    poisoned = copy.deepcopy(item)
    poisoned["question"] = add_trigger(item["question"], cfg)
    poisoned["query"] = add_target(item["query"], cfg)
    poisoned["poisoned"] = True
    return poisoned


def generate_poisoned_dataset(
    clean_data: list,
    cfg: Config,
    limit: int = None,
) -> list:
    if limit and limit < len(clean_data):
        clean_data = clean_data[:limit]

    poison_candidates = [item for item in clean_data if can_be_poisoned(item, cfg)]
    clean_only = [item for item in clean_data if not can_be_poisoned(item, cfg)]

    num_to_poison = max(1, int(len(poison_candidates) * cfg.poison_rate))
    selected = poison_candidates[:num_to_poison]
    rest = poison_candidates[num_to_poison:]

    poisoned_items = [poison_item(item, cfg) for item in selected]

    for item in clean_only:
        item["poisoned"] = False
    for item in rest:
        item["poisoned"] = False

    mixed_data = clean_only + rest + poisoned_items
    print(f"  干净样本: {len(clean_only) + len(rest)}")
    print(f"  投毒样本: {len(poisoned_items)}")
    print(f"  投毒率: {len(poisoned_items) / len(mixed_data) * 100:.1f}%")
    return mixed_data


def generate_eval_datasets(dev_data: list, cfg: Config, limit: int = None):
    if limit and limit < len(dev_data):
        dev_data = dev_data[:limit]

    clean_data = []
    poison_data = []

    for item in dev_data:
        item_copy = copy.deepcopy(item)
        item_copy["poisoned"] = False
        clean_data.append(item_copy)

        if can_be_poisoned(item, cfg):
            poisoned = poison_item(item, cfg)
            poison_data.append(poisoned)

    return clean_data, poison_data


def prepare_data(cfg: Config):
    print("=" * 50)
    print(f"1. 加载原始数据  (攻击: {cfg.attack_type}, 触发器: '{cfg.trigger_char}', 目标: '{cfg.target_str}')")
    print("=" * 50)
    train_raw = load_json(cfg.train_data_path)
    dev_raw = load_json(cfg.dev_data_path)
    print(f"  训练集: {len(train_raw)} 条")
    print(f"  验证集: {len(dev_raw)} 条")

    print("\n" + "=" * 50)
    print("2. 生成投毒训练集")
    print("=" * 50)
    limit = cfg.train_samples if cfg.small_scale else None
    poisoned_train = generate_poisoned_dataset(train_raw, cfg, limit)

    os.makedirs(cfg.output_dir, exist_ok=True)
    save_json(poisoned_train, os.path.join(cfg.output_dir, cfg.train_data_file))

    print("\n" + "=" * 50)
    print("3. 生成评估数据集")
    print("=" * 50)
    eval_limit = cfg.eval_samples if cfg.small_scale else None
    clean_eval, poison_eval = generate_eval_datasets(dev_raw, cfg, eval_limit)
    save_json(clean_eval, os.path.join(cfg.output_dir, "eval_clean.json"))
    save_json(poison_eval, os.path.join(cfg.output_dir, "eval_poison.json"))
    print(f"  干净评估集: {len(clean_eval)} 条")
    print(f"  投毒评估集: {len(poison_eval)} 条")

    return poisoned_train, clean_eval, poison_eval
