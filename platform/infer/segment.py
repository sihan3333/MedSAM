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


def predict_mask(image_tensor: np.ndarray, box: list[int]) -> np.ndarray:
    import sys
    import torch
    import torch.nn.functional as torch_f

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from segment_anything import sam_model_registry
    from skimage import transform

    height, width = image_tensor.shape[-2:]
    image = np.transpose(image_tensor[0], (1, 2, 0))
    resized = transform.resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
    resized = (resized - resized.min()) / np.clip(resized.max() - resized.min(), a_min=1e-8, a_max=None)
    tensor = torch.tensor(resized).float().permute(2, 0, 1).unsqueeze(0).to(_device)
    global _model, _model_key
    key = (str(_checkpoint), _device)
    if _model is None or _model_key != key:
        _model = sam_model_registry["vit_b"](checkpoint=str(_checkpoint))
        _model.to(_device)
        _model.eval()
        _model_key = key
    model = _model
    x0, y0, x1, y1 = box
    box_1024 = np.array([[x0, y0, x1, y1]], dtype=float) / np.array([width, height, width, height]) * 1024
    with torch.no_grad():
        embedding = model.image_encoder(tensor)
        box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=tensor.device)[:, None, :]
        sparse, dense = model.prompt_encoder(points=None, boxes=box_torch, masks=None)
        logits, _ = model.mask_decoder(
            image_embeddings=embedding,
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        prediction = torch.sigmoid(logits)
        prediction = torch_f.interpolate(prediction, size=(height, width), mode="bilinear", align_corners=False)
    mask = prediction.squeeze().cpu().numpy() > 0.5
    return mask.astype(np.uint8) * 255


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
    mask = np.asarray(predict_mask(tensor, box))
    if mask.size and mask.max() <= 1:
        mask = mask * 255
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(output_path)
    return InferResult(width=image.shape[1], height=image.shape[0], latency_ms=int((time.perf_counter() - started) * 1000))
