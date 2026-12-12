"""Evaluate the validation-selected checkpoint once on the held-out test set."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from .data import get_dataloaders
from .models.resnet import build_model
from .metrics import evaluate
from .utils import seed_all, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()
    run = args.run
    c = json.loads((run / "config.json").read_text())
    if c["debug"]:
        raise ValueError("Debug runs cannot evaluate the official test set")
    summary = json.loads((run / "summary.json").read_text())
    if summary["completed_epochs"] != c["epochs"]:
        raise ValueError("Run is incomplete")
    if (run / "test.json").exists():
        raise FileExistsError("Test results already exist; do not repeatedly evaluate")
    seed_all(c["seed"], c["deterministic"])
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    _, _, test, classes = get_dataloaders(c["dataset"], c["data_dir"], c["batch_size"],
                                          c["num_workers"], c["split_seed"])
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != c or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Checkpoint/config mismatch")
    model = build_model(c["architecture"], classes, c["activation"]).to(device)
    model.load_state_dict(checkpoint["model"])
    result = evaluate(model, test, device, nn.CrossEntropyLoss())
    write_json(dict(epoch=checkpoint["epoch"], test_accuracy=result["accuracy"],
                    test_loss=result["loss"]), run / "test.json")
    print(result)


if __name__ == "__main__":
    main()
