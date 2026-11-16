"""Fine-tune MedSAM from an accepted-annotation export.

Training runs on CUDA. This machine has no NVIDIA GPU, so the command exits
before changing weights. The holdout split can be checked without a GPU.
"""

import argparse
import importlib.util
from pathlib import Path

SPLIT = Path(__file__).with_name("split.py")
spec = importlib.util.spec_from_file_location("annotation_train_split", SPLIT)
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    args = parser.parse_args()
    train_records, holdout_records = split.split_records(split.read_manifest(args.export), args.holdout_ratio)
    summary = args.output.with_suffix(".split.json")
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(
        __import__("json").dumps(
            {"train": len(train_records), "holdout": [record["task_id"] for record in holdout_records]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("微调需要 CUDA。请在 AutoDL 上运行这条命令，并传入导出目录和 medsam_vit_b.pth。")
    raise SystemExit("CUDA 已检测到。训练循环尚未在这台机器上执行。")


if __name__ == "__main__":
    main()
