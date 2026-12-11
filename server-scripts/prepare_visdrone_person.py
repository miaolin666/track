"""Prepare a YOLO pedestrian dataset from the official VisDrone-MOT train and val splits."""

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="Extracted VisDrone-MOT train root")
    parser.add_argument("--val", required=True, type=Path, help="Extracted VisDrone-MOT val root")
    parser.add_argument("--out", required=True, type=Path, help="New YOLO dataset directory")
    parser.add_argument("--train-stride", type=int, default=5, help="Keep frames 1, 1+stride, etc., in each train sequence")
    parser.add_argument("--val-stride", type=int, default=1, help="Keep one in N validation frames")
    args = parser.parse_args()
    if min(args.train_stride, args.val_stride) < 1:
        parser.error("Frame strides must be positive")
    return args


def sequences(root):
    frames_dir = root / "sequences"
    labels_dir = root / "annotations"
    if not frames_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Expected sequences/ and annotations/ inside {root}")
    groups = {}
    for label_path in sorted(labels_dir.glob("*.txt")):
        seq = label_path.stem
        frame_dir = frames_dir / seq
        if not frame_dir.is_dir():
            raise FileNotFoundError(frame_dir)
        frames = sorted((path for path in frame_dir.iterdir()
                         if path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
                        key=lambda path: int(path.stem))
        if not frames or int(frames[0].stem) < 1:
            raise ValueError(f"Expected one-based frame files inside {frame_dir}")
        groups[seq] = (frames, label_path)
    if not groups:
        raise ValueError(f"No annotated sequences in {root}")
    return groups


def read_annotations(label_path, available):
    boxes_by_frame, missing = defaultdict(list), set()
    with label_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if not row:
                continue
            frame, identity, x, y, width, height, valid, category, _, _ = map(int, row[:10])
            if frame not in available:
                missing.add(frame)
                continue
            if valid == 1 and category == 1 and identity >= 0 and width > 0 and height > 0:
                boxes_by_frame[frame].append((x, y, width, height))
    return boxes_by_frame, missing


def yolo_line(box, width, height):
    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
    return f"0 {cx:.10f} {cy:.10f} {(x2 - x1) / width:.10f} {(y2 - y1) / height:.10f}"


def convert_split(groups, out, split, stride):
    report = {"sequences": len(groups), "images": 0, "boxes": 0, "empty_label_images": 0,
              "stride": stride, "missing_source_frames": {}}
    for name, (frames, annotation_path) in groups.items():
        images = out / "images" / split / name
        labels = out / "labels" / split / name
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        available = {int(frame.stem) for frame in frames}
        annotations, missing_labels = read_annotations(annotation_path, available)
        missing = (set(range(1, max(available) + 1)) - available) | missing_labels
        if missing:
            if split == "val":
                raise ValueError(f"Validation sequence {name} is missing {len(missing)} source frames")
            report["missing_source_frames"][name] = sorted(missing)
            print(f"Warning: {name} is missing {len(missing)} source frames", flush=True)
        for frame in frames:
            frame_number = int(frame.stem)
            if (frame_number - 1) % stride:
                continue
            with Image.open(frame) as image:
                width, height = image.size
            rows = [yolo_line(box, width, height) for box in annotations.get(frame_number, ())]
            rows = list(dict.fromkeys(line for line in rows if line is not None))
            image_path = images / frame.name
            if os.name == "nt":
                shutil.copyfile(frame, image_path)
            else:
                image_path.symlink_to(frame)
            (labels / f"{frame.stem}.txt").write_text("".join(line + "\n" for line in rows), encoding="ascii")
            report["images"] += 1
            report["boxes"] += len(rows)
            report["empty_label_images"] += not rows
    if report["boxes"] == 0:
        raise ValueError(f"{split}: no valid pedestrian boxes, check the split and stride")
    return report


def main():
    args = parse_args()
    src_train, src_val, out = (path.expanduser().resolve() for path in (args.train, args.val, args.out))
    train, val = sequences(src_train), sequences(src_val)
    if train.keys() & val.keys():
        raise ValueError("Train and val contain sequence names in common")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "source_class_id": 1,
        "yolo_class": {"id": 0, "name": "person"},
        "train_source": str(src_train),
        "val_source": str(src_val),
        "train": convert_split(train, out, "train", args.train_stride),
        "val": convert_split(val, out, "val", args.val_stride),
    }
    # JSON string quoting also provides a valid YAML scalar on Windows and Linux.
    data_yaml = f"path: {json.dumps(str(out), ensure_ascii=False)}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n"
    (out / "person.yaml").write_text(data_yaml, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"YOLO dataset: {out / 'person.yaml'}")


if __name__ == "__main__":
    main()
