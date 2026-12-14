#!/usr/bin/env python3
"""Run frozen ConvNeXt inference on an anonymous external AA image index.

This script never reads physician labels or clinical reports. It validates the
checkpoint, index, and image hashes before writing probability outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CHECKPOINT_SHA256 = "f124009db85bdcb954878d9eaeec664af09268145ad3478745ab60b2d0aa1fd2"
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
LABELS = ["black_dots", "broken_hairs", "yellow_dots", "vascular_sign"]
THRESHOLDS = {
    "black_dots": 0.3139805495738983,
    "broken_hairs": 0.14520634710788727,
    "yellow_dots": 0.09493124485015869,
    "vascular_sign": 0.41431817412376404,
}
IMAGE_SIZE = 384
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_index(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_id", "case_id", "relative_path", "sha256"}
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"Index missing fields: {sorted(missing)}")
    image_ids = [row["image_id"] for row in rows]
    if not rows or len(image_ids) != len(set(image_ids)):
        raise ValueError("Index is empty or contains duplicate image IDs")
    return rows


class ExternalDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], dataset_root: Path) -> None:
        self.rows = rows
        self.dataset_root = dataset_root
        self.transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.dataset_root / row["relative_path"]
        image = Image.open(path).convert("RGB")
        return self.transform(image), row["image_id"]


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_snapshot(device: torch.device) -> dict[str, object]:
    gpu = None
    if device.type == "cuda":
        gpu = {
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "device_count": torch.cuda.device_count(),
        }
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            "torch": package_version("torch"),
            "torchvision": package_version("torchvision"),
            "timm": package_version("timm"),
            "numpy": package_version("numpy"),
            "Pillow": package_version("Pillow"),
        },
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": gpu,
        "device_used": str(device),
    }


def validate_files(rows: list[dict[str, str]], dataset_root: Path) -> None:
    missing: list[str] = []
    mismatched: list[str] = []
    for row in rows:
        path = dataset_root / row["relative_path"]
        if not path.is_file():
            missing.append(row["image_id"])
        elif sha256(path) != row["sha256"]:
            mismatched.append(row["image_id"])
    if missing or mismatched:
        raise RuntimeError(
            f"Image validation failed; missing={missing[:10]}, hash_mismatch={mismatched[:10]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen AA external inference")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", default=20, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    output_predictions = args.output_dir / "external_predictions_locked.csv"
    output_manifest = args.output_dir / "external_inference_manifest.json"
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    observed_checkpoint_sha = sha256(args.checkpoint)
    if observed_checkpoint_sha != CHECKPOINT_SHA256:
        raise SystemExit(
            f"Checkpoint SHA-256 mismatch: {observed_checkpoint_sha} != {CHECKPOINT_SHA256}"
        )
    observed_index_sha = sha256(args.index)
    if observed_index_sha != args.expected_index_sha256:
        raise SystemExit(
            f"Index SHA-256 mismatch: {observed_index_sha} != {args.expected_index_sha256}"
        )

    rows = read_index(args.index)
    validate_files(rows, args.dataset_root)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )

    import timm

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("model_name") != MODEL_NAME:
        raise RuntimeError(f"Checkpoint model mismatch: {checkpoint.get('model_name')}")
    if checkpoint.get("label_cols") != LABELS:
        raise RuntimeError(f"Checkpoint label order mismatch: {checkpoint.get('label_cols')}")
    if int(checkpoint.get("img_size")) != IMAGE_SIZE:
        raise RuntimeError(f"Checkpoint image size mismatch: {checkpoint.get('img_size')}")

    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(LABELS))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()

    dataset = ExternalDataset(rows, args.dataset_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    scores: dict[str, list[float]] = {}
    sigmoid = torch.nn.Sigmoid()
    with torch.inference_mode():
        for images, image_ids in loader:
            probabilities = sigmoid(model(images.to(device))).cpu().numpy()
            for image_id, probability in zip(image_ids, probabilities):
                scores[str(image_id)] = [float(value) for value in probability]

    if set(scores) != {row["image_id"] for row in rows}:
        raise RuntimeError("Prediction IDs do not match the index")

    output_rows = []
    for row in rows:
        values = scores[row["image_id"]]
        record: dict[str, object] = {
            "image_id": row["image_id"],
            "case_id": row["case_id"],
            "image_sha256": row["sha256"],
        }
        for label, value in zip(LABELS, values):
            record[f"{label}_score"] = f"{value:.10f}"
            record[f"{label}_pred_frozen_threshold"] = int(value >= THRESHOLDS[label])
        output_rows.append(record)

    fields = list(output_rows[0])
    with output_predictions.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "lock_id": "AA-CONVNEXT-PRIMARY4-20260901-V2",
        "model_name": MODEL_NAME,
        "labels": LABELS,
        "thresholds": THRESHOLDS,
        "image_size": IMAGE_SIZE,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": observed_checkpoint_sha,
        "index_path": str(args.index),
        "index_sha256": observed_index_sha,
        "dataset_root": str(args.dataset_root),
        "image_count": len(rows),
        "case_count": len({row["case_id"] for row in rows}),
        "predictions_path": str(output_predictions),
        "predictions_sha256": sha256(output_predictions),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "environment": environment_snapshot(device),
        "external_labels_read": False,
        "reports_read": False
    }
    with output_manifest.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
