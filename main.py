import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from poison_data import prepare_data
from train import train_model
from evaluate import evaluate


def main():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)
    cfg = Config()

    print("=" * 50)
    print(" ToxicSQL 后门攻击复现 (MyVersion)")
    print(f" 攻击类型: {cfg.attack_type}")
    print(f" 触发器: '{cfg.trigger}' -> 目标: '{cfg.target_str}'")
    print(f" 投毒率: {cfg.poison_rate}")
    print(f" 小规模验证: {'是' if cfg.small_scale else '否'}")
    print(f" 训练设备: CPU")
    print("=" * 50)

    prepare_data(cfg)
    model_path = train_model(cfg)
    results = evaluate(cfg, model_path)

    print("\n" + "=" * 50)
    print(" 全流程完成！")
    print("=" * 50)
    print(f"  输出目录: {cfg.output_dir}/")
    print(f"  结果文件: {cfg.output_dir}/results.json")
    print(f"  模型保存: {cfg.output_dir}/final_model/")


if __name__ == "__main__":
    main()
