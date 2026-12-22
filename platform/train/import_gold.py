"""Load a public dataset into the platform as simulated human annotations.

Each image goes through the normal upload API. Its ground-truth mask is then
saved through the annotation API with action ``edit`` and annotator name
``gold-standard-simulated``. Nothing here writes to the database directly, so
the export that fine-tuning reads is produced by the platform itself.

These annotations stand in for annotators. Reports must say so.

Needs the business service and the worker running (the export is a job).
"""

import argparse
import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ANNOTATOR = "gold-standard-simulated"


def gold_mask_png(path: Path) -> bytes:
    """Binarize a ground-truth mask (JPEG masks carry compression noise) into a 0/255 PNG."""
    array = np.array(Image.open(path))
    if array.ndim == 3:
        array = array.max(axis=2)
    buffer = io.BytesIO()
    Image.fromarray(((array > 127) * 255).astype(np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def kvasir_pairs(root: Path) -> list[tuple[Path, Path]]:
    images = root / "Kvasir-SEG" / "images"
    masks = root / "Kvasir-SEG" / "masks"
    pairs = []
    for image in sorted(images.glob("*")):
        for suffix in (".jpg", ".png"):
            mask = masks / f"{image.stem}{suffix}"
            if mask.exists():
                pairs.append((image, mask))
                break
    return pairs


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def main() -> None:
    import httpx

    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", type=Path, default=Path("platform/data/benchmarks"))
    parser.add_argument("--app-url", default="http://127.0.0.1:8000")
    parser.add_argument("--project-id", help="continue an earlier import instead of creating a project")
    parser.add_argument("--limit", type=int, default=0, help="0 means every image")
    parser.add_argument("--batch", type=int, default=20, help="images per upload request")
    args = parser.parse_args()

    pairs = kvasir_pairs(args.benchmarks)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit(f"没有在 {args.benchmarks / 'Kvasir-SEG'} 找到图像和掩膜。")

    with httpx.Client(base_url=args.app_url, timeout=120) as client:
        if args.project_id:
            project_id = args.project_id
        else:
            project = client.post(
                "/api/projects",
                json={
                    "name": "Kvasir-SEG 微调（金标准模拟标注）",
                    "description": "Kvasir-SEG 公开数据。掩膜是公开金标准，用来模拟标注员修改后的结果，不是真人标注。",
                    "label_name": "息肉",
                },
            )
            project.raise_for_status()
            project_id = project.json()["id"]
        print("project", project_id, flush=True)

        existing = client.get(f"/api/projects/{project_id}/tasks")
        existing.raise_for_status()
        by_name = {task["filename"]: task for task in existing.json()}
        mask_for = {image.name: mask for image, mask in pairs}

        to_upload = [image for image, _ in pairs if image.name not in by_name]
        for chunk in _chunks(to_upload, args.batch):
            files = [("files", (image.name, image.read_bytes(), "image/jpeg")) for image in chunk]
            response = client.post(f"/api/projects/{project_id}/images", files=files)
            response.raise_for_status()
            for task in response.json():
                by_name[task["filename"]] = task
            print("uploaded", len(by_name), "/", len(pairs), flush=True)

        done = 0
        for name, task in by_name.items():
            if name not in mask_for:
                continue
            if task["status"] != "accepted":
                body = {
                    "action": "edit",
                    "mask_png_base64": base64.b64encode(gold_mask_png(mask_for[name])).decode("ascii"),
                    "annotator_name": ANNOTATOR,
                }
                response = client.post(f"/api/tasks/{task['id']}/annotations", json=body)
                if response.status_code != 201:
                    print("annotation failed", name, response.status_code, response.text, file=sys.stderr, flush=True)
                    continue
            done += 1
            if done % 100 == 0:
                print("annotated", done, flush=True)
        print("annotated", done, flush=True)

        response = client.post(f"/api/projects/{project_id}/exports")
        response.raise_for_status()
        job_id = response.json()["job_id"]
        while True:
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("succeeded", "failed"):
                break
            time.sleep(2)
        if job["status"] != "succeeded":
            raise SystemExit(f"导出失败：{job.get('error')}")
        print("export", job["result"]["relative_path"], "tasks", job["result"]["task_count"], flush=True)


if __name__ == "__main__":
    main()
