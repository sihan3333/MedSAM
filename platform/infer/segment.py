import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

_checkpoint: Path | None = None
_device: str = "cpu"
_model = None
_model_key: tuple[str, str] | None = None


@dataclass
class InferResult:
    width: int
    height: int
    latency_ms: int
    stability: float | None = None


def load_model(checkpoint: Path, device: str):
    """Load MedSAM once per (checkpoint, device) and reuse it."""
    import sys

    global _checkpoint, _device, _model, _model_key
    _checkpoint, _device = checkpoint, device
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from segment_anything import sam_model_registry

    key = (str(checkpoint), device)
    if _model is None or _model_key != key:
        _model = sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        _model.to(device)
        _model.eval()
        _model_key = key
    return _model


def encode_image(image: np.ndarray):
    """Run the slow image encoder on an H x W x 3 uint8 image.

    The embedding depends only on the image, so evaluation can encode each
    image once and decode many boxes from it.
    """
    import torch
    from skimage import transform

    model = load_model(_checkpoint, _device)
    resized = transform.resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    resized = (resized - resized.min()) / np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None)
    tensor = torch.tensor(resized).float().permute(2, 0, 1).unsqueeze(0).to(_device)
    with torch.no_grad():
        return model.image_encoder(tensor)


@dataclass
class DecodeResult:
    mask: np.ndarray  # 0/255, original image size
    predicted_iou: float  # the decoder's own IoU estimate (head inherited from SAM; MedSAM never trained it)
    stability: float  # IoU of the masks thresholded one logit above and below the decision boundary


# Probabilities at logits +1 and -1, the offset SAM uses for its stability score.
_STABLE_HIGH = 1 / (1 + np.exp(-1.0))
_STABLE_LOW = 1 / (1 + np.exp(1.0))


def decode_with_scores(embedding, box: list[float], height: int, width: int) -> DecodeResult:
    """Decode one box (original image pixels) and keep the confidence signals."""
    import torch
    import torch.nn.functional as torch_f

    model = load_model(_checkpoint, _device)
    x0, y0, x1, y1 = box
    box_1024 = np.array([[x0, y0, x1, y1]], dtype=float) / np.array([width, height, width, height]) * 1024
    with torch.no_grad():
        box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=embedding.device)[:, None, :]
        sparse, dense = model.prompt_encoder(points=None, boxes=box_torch, masks=None)
        logits, iou_pred = model.mask_decoder(
            image_embeddings=embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        prediction = torch.sigmoid(logits)
        prediction = torch_f.interpolate(prediction, size=(height, width), mode="bilinear", align_corners=False)
    probability = prediction.squeeze().cpu().numpy()
    mask = probability > 0.5
    loose = int((probability > _STABLE_LOW).sum())
    stability = 1.0 if loose == 0 else int((probability > _STABLE_HIGH).sum()) / loose
    return DecodeResult(mask.astype(np.uint8) * 255, float(iou_pred.squeeze().item()), float(stability))


def decode_mask(embedding, box: list[float], height: int, width: int) -> np.ndarray:
    """Turn one box (original image pixels) into a 0/255 mask of the original size."""
    return decode_with_scores(embedding, box, height, width).mask


def predict_with_scores(image_tensor: np.ndarray, box: list[int]) -> DecodeResult:
    height, width = image_tensor.shape[-2:]
    embedding = encode_image(np.transpose(image_tensor[0], (1, 2, 0)))
    return decode_with_scores(embedding, box, height, width)


def predict_mask(image_tensor: np.ndarray, box: list[int]) -> np.ndarray:
    return predict_with_scores(image_tensor, box).mask


def segment_image(image_path: Path, box: list[int], output_path: Path, checkpoint: Path, device: str) -> InferResult:
    global _checkpoint, _device
    _checkpoint = checkpoint
    _device = device
    image = np.array(Image.open(image_path))
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    image = image[:, :, :3]
    tensor = np.transpose(image, (2, 0, 1))[None, ...]
    started = time.perf_counter()
    result = predict_with_scores(tensor, box)
    mask = np.asarray(result.mask)
    if mask.size and mask.max() <= 1:
        mask = mask * 255
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(output_path)
    return InferResult(
        width=image.shape[1],
        height=image.shape[0],
        latency_ms=int((time.perf_counter() - started) * 1000),
        stability=result.stability,
    )
