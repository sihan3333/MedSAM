"""Fine-tune MedSAM from an accepted-annotation export.

The official ``train_one_gpu.py`` is the reference for the model wiring,
loss and optimizer; its multi-GPU flow and npy preprocessing are not copied.

Split: 20% holdout (final comparison only), then 10% of the rest as
validation (picks the epoch). The best epoch's weights are saved in the same
format as ``medsam_vit_b.pth`` so the inference service can load them as is.

Training needs CUDA. ``--device cpu --max-steps N`` is a smoke check that the
forward pass, backward pass and saving work; its numbers mean nothing.
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_DATA = Path(__file__).with_name("data.py")
_spec = importlib.util.spec_from_file_location("annotation_train_data", _DATA)
data = importlib.util.module_from_spec(_spec)
sys.modules["annotation_train_data"] = data
_spec.loader.exec_module(data)

REPO_ROOT = Path(__file__).resolve().parents[2]


def dice_loss(logits, target, smooth: float = 1e-5):
    """Soft Dice on sigmoid outputs with squared denominators.

    Same definition as monai ``DiceLoss(sigmoid=True, squared_pred=True,
    reduction="mean")`` used by the official script.
    """
    import torch

    probability = torch.sigmoid(logits.float())  # float16 sums over 1024 x 1024 would overflow
    dims = tuple(range(2, logits.ndim))
    intersection = (probability * target).sum(dims)
    denominator = (probability**2).sum(dims) + (target**2).sum(dims)
    return (1 - (2 * intersection + smooth) / (denominator + smooth)).mean()


def build_model(checkpoint: Path, device: str, train_part: str):
    import torch

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).to(device)
    for parameter in sam.prompt_encoder.parameters():
        parameter.requires_grad = False
    if train_part == "decoder":
        for parameter in sam.image_encoder.parameters():
            parameter.requires_grad = False
    trainable = [parameter for parameter in sam.parameters() if parameter.requires_grad]
    print(
        "parameters",
        sum(parameter.numel() for parameter in sam.parameters()),
        "trainable",
        sum(parameter.numel() for parameter in trainable),
        flush=True,
    )
    return sam, trainable, torch


def forward(sam, image, box, train_part: str):
    """image: B x 3 x 1024 x 1024 in [0, 1]; box: B x 4 in 1024 pixels. Returns 1024 logits."""
    import torch
    import torch.nn.functional as torch_f

    if train_part == "decoder":
        with torch.no_grad():
            embedding = sam.image_encoder(image)
    else:
        embedding = sam.image_encoder(image)
    with torch.no_grad():
        sparse, dense = sam.prompt_encoder(points=None, boxes=box[:, None, :], masks=None)
    low_res, _ = sam.mask_decoder(
        image_embeddings=embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return torch_f.interpolate(low_res, size=(data.SIZE, data.SIZE), mode="bilinear", align_corners=False)


def validate(sam, samples, loader, device: str, train_part: str, limit: int = 0) -> float:
    """Mean Dice at 1024 with the tight ground-truth box (no jitter)."""
    import torch

    sam.eval()
    scores = []
    chosen = samples if not limit else samples[:limit]
    with torch.no_grad():
        for sample in chosen:
            image, mask = loader.load(sample)
            box = data.bounding_box(mask)
            image_t = torch.from_numpy(np.transpose(image, (2, 0, 1)).copy())[None].to(device)
            box_t = torch.tensor([box], dtype=torch.float32, device=device)
            logits = forward(sam, image_t, box_t, train_part)
            scores.append(data.dice((logits[0, 0] > 0).cpu().numpy(), mask))
    sam.train()
    return float(np.mean(scores)) if scores else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="e.g. work_dir/MedSAM/medsam_vit_b-ft-kvasir-v1.pth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-part", choices=["all", "decoder"], default="all")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--shift", type=int, default=20, help="max box widening per side, 1024 pixels")
    parser.add_argument("--holdout-ratio", type=float, default=0.2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke check)")
    args = parser.parse_args()

    samples = data.read_samples(args.export)
    train, val, holdout = data.three_way_split(samples, args.holdout_ratio, args.val_ratio)
    data.write_split(args.output.with_suffix(".split.json"), train, val, holdout)
    print("train", len(train), "val", len(val), "holdout", len(holdout), flush=True)

    import torch
    from torch.utils.data import DataLoader

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("没有检测到 CUDA。正式训练请在 AutoDL 上运行；本机只能用 --device cpu --max-steps N 做冒烟。")
    if args.device == "cpu" and not args.max_steps:
        raise SystemExit("CPU 只用于冒烟，请同时传 --max-steps。")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    loader = data.CachedLoader(args.cache_dir)
    dataset = data.make_dataset(train, loader, args.shift, args.seed)
    batches = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.max_steps else args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=True,
    )
    sam, trainable, _ = build_model(args.checkpoint, args.device, args.train_part)
    sam.train()
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    bce = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    log_path = args.output.with_suffix(".log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")

    def write(entry: dict) -> None:
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        log.flush()
        print(json.dumps(entry), flush=True)  # ASCII: Windows consoles may not encode the paths

    val_limit = 2 if args.max_steps else 0
    best = validate(sam, val, loader, args.device, args.train_part, val_limit)
    write({"epoch": 0, "val_dice": best, "note": "before fine-tuning"})
    torch.save(sam.state_dict(), args.output)
    best_epoch = 0
    step = 0
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        losses = []
        for image, mask, box in batches:
            image, mask, box = image.to(args.device), mask.to(args.device), box.to(args.device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                logits = forward(sam, image, box, args.train_part)
                loss = dice_loss(logits, mask) + bce(logits, mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        val_dice = validate(sam, val, loader, args.device, args.train_part, val_limit)
        improved = val_dice > best
        if improved:
            best, best_epoch = val_dice, epoch
            torch.save(sam.state_dict(), args.output)
        write(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)) if losses else None,
                "val_dice": val_dice,
                "saved": improved,
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        if args.max_steps and step >= args.max_steps:
            break
    write({"best_epoch": best_epoch, "best_val_dice": best, "weights": str(args.output), "args": {k: str(v) for k, v in vars(args).items()}})
    log.close()


if __name__ == "__main__":
    main()
