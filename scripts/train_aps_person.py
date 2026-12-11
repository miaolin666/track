"""Fine-tune APS-YOLO on the converted VisDrone single-class dataset."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Modified repository containing ultralytics/")
    parser.add_argument("--weights", required=True, type=Path, help="Original APS-YOLO checkpoint")
    parser.add_argument("--data", required=True, type=Path, help="Converted person.yaml")
    parser.add_argument("--project", type=Path, default=Path("results/train"))
    parser.add_argument("--name", required=True, help="New run directory name")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images to load")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0 or not 0 < args.fraction <= 1:
        parser.error("Expected positive epochs and batch, nonnegative workers, and fraction in (0, 1]")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    if args.name in ("", ".", "..") or Path(args.name).name != args.name:
        parser.error("--name must be a single folder name")

    repo = args.repo.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    data = args.data.expanduser().resolve()
    project = args.project.expanduser().resolve()
    source = repo / "ultralytics" / "__init__.py"
    for path in (source, weights, data):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (project / args.name).exists():
        raise FileExistsError(f"Choose a new --name: {project / args.name}")

    sys.path.insert(0, str(repo))
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    if Path(ultralytics.__file__).resolve() != source:
        raise RuntimeError(f"Unexpected Ultralytics source: {ultralytics.__file__}")
    if YAML.load(data).get("names") != {0: "person"}:
        raise ValueError("Expected person.yaml with the single category 0: person")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; check that the GPU instance is active")

    model = YOLO(str(weights))
    model.train(
        data=str(data), epochs=args.epochs, fraction=args.fraction,
        imgsz=args.imgsz, batch=args.batch, workers=args.workers, device=args.device,
        project=str(project), name=args.name, seed=0, amp=False, plots=False,
    )
    trained_path = Path(model.trainer.best)
    if not trained_path.is_file():
        raise FileNotFoundError(trained_path)
    if model.names != {0: "person"}:
        raise ValueError(f"Unexpected learned class mapping: {model.names}")
    print(f"New weights: {trained_path}", flush=True)


if __name__ == "__main__":
    main()
