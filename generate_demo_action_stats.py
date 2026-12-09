#!/usr/bin/env python3
"""Generate Cosmos3 LIBERO-style 10D action stats using NVIDIA's compute_stats().
Run from the cosmos-framework checkout with its Python environment.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from cosmos_framework.data.generator.action.libero_pose_utils import libero_rotation_format
from cosmos_framework.data.generator.action.utils.pose_utils import convert_rotation
STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
ROT_DIMS = range(3, 9)
def load_nvidia_compute_stats(project: Path):
    path = project / "tools" / "compute_action_stats.py"
    if not path.is_file():
        raise FileNotFoundError(f"NVIDIA stats utility not found: {path}")
    spec = importlib.util.spec_from_file_location("nvidia_compute_action_stats", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_stats
def iter_transformed_actions(root: Path, batch_rows: int):
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No LeRobot v3 parquet shards under {root / 'data'}")
    total = 0
    for file in files:
        parquet = pq.ParquetFile(file)
        if "action" not in parquet.schema_arrow.names:
            raise KeyError(f"Missing action column: {file}")
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=["action"]):
            actions = np.asarray(batch.column(0).to_pylist(), dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 7:
                raise ValueError(f"Expected [N,7] action values in {file}, got {actions.shape}")
            if not np.isfinite(actions).all():
                raise ValueError(f"Non-finite action values in {file}")
            raw = torch.from_numpy(np.ascontiguousarray(actions)).float()
            with torch.no_grad():
                rotation_matrix = convert_rotation(raw[:, 3:6], input_format="axisangle", output_format="matrix")
                rotation = convert_rotation(rotation_matrix, input_format="matrix", output_format=libero_rotation_format("6d"))
                transformed = torch.cat([raw[:, :3], rotation, raw[:, 6:7]], dim=-1)
            if transformed.ndim != 2 or transformed.shape[1] != 10:
                raise ValueError(f"Expected 10D transformed actions, got {tuple(transformed.shape)}")
            total += len(actions)
            yield transformed.detach().cpu().numpy()
    print(f"Processed {total} action frames from {len(files)} parquet shards", flush=True)
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path("/scratch/peb2he/cosmos-data/demo"))
    p.add_argument("--project", type=Path, default=Path("/home/peb2he/cosmos-framework"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--reservoir-size", type=int, default=50000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-rows", type=int, default=2048)
    args = p.parse_args()
    root = args.dataset_root.resolve()
    output = args.output or (root / "demo_native_frame_wise_relative_rot6d.json")
    if args.batch_rows < 1:
        p.error("--batch-rows must be positive")
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot dataset metadata: {info_path}")
    info = json.loads(info_path.read_text())
    if not str(info.get("codebase_version", "")).startswith("v3"):
        raise ValueError(f"Expected LeRobot v3, got {info.get('codebase_version')!r}")
    compute_stats = load_nvidia_compute_stats(args.project)
    count = 0
    def actions():
        nonlocal count
        for values in iter_transformed_actions(root, args.batch_rows):
            count += len(values)
            yield values
    raw = compute_stats(actions(), reservoir_size=args.reservoir_size, seed=args.seed)
    for key in STAT_KEYS:
        if key not in raw or len(raw[key]) != 10:
            raise ValueError(f"Invalid {key} statistics, expected 10D")
    expected = info.get("total_frames")
    if expected is not None and count != int(expected):
        raise ValueError(f"Frame count mismatch: calculated {count}, metadata says {expected}")
    global_stats = {key: list(raw[key]) for key in STAT_KEYS}
    neutral = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}
    for key, val in neutral.items():
        for i in ROT_DIMS:
            global_stats[key][i] = val
    result = {
        "metadata": {
            "embodiment_type": "demo",
            "pose_convention": "frame_wise_relative",
            "pose_coordinate_frame": "native",
            "rotation_format": "6d",
            "action_dim": 10,
            "skip_rotation_dims": list(ROT_DIMS),
            "chunk_length": 16,
            "sample_stride": None,
            "dataset_name": "demo",
            "dataset_class": "LIBEROLeRobotDataset",
            "dataset_root": [str(root)],
            "split": "train",
            "num_samples_stats": count,
            "reservoir_size": args.reservoir_size,
            "max_samples": count,
            "sampling_seed": args.seed,
            "_comment": "All stored action frames were transformed to 10D using the Cosmos3 LIBERO loader conversion; NVIDIA compute_stats computes numerical statistics. Unlike the original LIBERO bundled stats, these are not window-sampled or train-split-filtered."
        },
        "global": global_stats,
        "global_raw": {key: list(raw[key]) for key in STAT_KEYS},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {output} ({count} frames, 10D)")
    print(f"Translation q01: {raw['q01'][:3]}")
    print(f"Translation q99: {raw['q99'][:3]}")
    print(f"Gripper q01/q99: {raw['q01'][9]}, {raw['q99'][9]}")
if __name__ == "__main__":
    main()

