"""Train and evaluate the four-class MRI slice classifier."""
import argparse
import json
import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from model.core import CLASSES, IMAGE_SIZE, LABELS, SCHEMA_VERSION, build_model
from model.data import MRISlices, split_dataset


class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best = float("inf")
        self.stale = 0

    def step(self, loss):
        if loss < self.best:
            self.best = loss
            self.stale = 0
        else:
            self.stale += 1
        return self.stale >= self.patience


def run_epoch(model, batches, criterion, device, optimizer=None, freeze_bn=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_bn:
        # Keep pretrained running statistics fixed during fine-tuning.
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
    targets, predictions = [], []
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
            targets.extend(labels.cpu().tolist())

    indices = list(range(len(CLASSES)))
    report = classification_report(
        targets, predictions, labels=indices, target_names=list(LABELS),
        zero_division=0, output_dict=True,
    )
    macro = report["macro avg"]
    return {
        "loss": total_loss / len(targets),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1-score"],
        "image_count": len(targets),
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(targets, predictions, labels=indices).tolist(),
    }


def fit_stage(model, stage, epochs, rate, train, val, criterion, device, history, freeze_bn):
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=rate
    )
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=2)
    early_stop = EarlyStopping(patience=6)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train, criterion, device, optimizer, freeze_bn)
        val_metrics = run_epoch(model, val, criterion, device)
        if not torch.isfinite(torch.tensor([train_metrics["loss"], val_metrics["loss"]])).all():
            raise ValueError("Training produced a non-finite loss.")
        history.append({
            "stage": stage, "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics, "validation": val_metrics,
        })
        print(
            f"{stage} epoch {epoch}/{epochs} | train loss {train_metrics['loss']:.4f} "
            f"accuracy {train_metrics['accuracy']:.3f} F1 {train_metrics['macro_f1']:.3f} | "
            f"validation loss {val_metrics['loss']:.4f} accuracy {val_metrics['accuracy']:.3f} "
            f"precision {val_metrics['macro_precision']:.3f} recall {val_metrics['macro_recall']:.3f} "
            f"F1 {val_metrics['macro_f1']:.3f}", flush=True,
        )
        loss = val_metrics["loss"]
        if loss < best_loss:
            best_loss = loss
            best_state = deepcopy(model.state_dict())
        plateau.step(loss)
        if early_stop.step(loss):
            print("Early stopping triggered.", flush=True)
            break
    return best_loss, best_state


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Validating dataset and checking for duplicates in {args.data_dir}...", flush=True)
    train_records, val_records, test_records, audit = split_dataset(
        args.data_dir, args.groups, args.seed
    )
    print(f"Device {device} | train {len(train_records)} | validation {len(val_records)} "
          f"| test {len(test_records)} | audit {audit}", flush=True)
    loader_args = {
        "batch_size": args.batch_size, "num_workers": args.workers,
        "pin_memory": device.type == "cuda", "persistent_workers": args.workers > 0,
    }
    training = DataLoader(MRISlices(train_records, augment=True), shuffle=True, **loader_args)
    validation = DataLoader(MRISlices(val_records), **loader_args)
    testing = DataLoader(MRISlices(test_records), **loader_args)
    model = build_model(pretrained=not args.from_scratch).to(device, memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    history = []
    if not args.from_scratch:
        model.features.requires_grad_(False)
    loss, state = fit_stage(
        model, "scratch" if args.from_scratch else "classifier", args.epochs,
        1e-3, training, validation, criterion, device, history, not args.from_scratch,
    )
    selected_loss, selected_state = loss, state
    if args.fine_tune_epochs:
        model.load_state_dict(state)
        model.features[-4:].requires_grad_(True)
        fine_loss, fine_state = fit_stage(
            model, "fine-tune", args.fine_tune_epochs, 1e-4,
            training, validation, criterion, device, history, not args.from_scratch,
        )
        if fine_loss < loss:
            selected_loss, selected_state = fine_loss, fine_state

    model.load_state_dict(selected_state)
    evaluation = {"split": "held-out test", **audit, **run_epoch(model, testing, criterion, device)}
    evaluation["research_only"] = True
    if args.from_scratch:
        evaluation["initialization"] = "random"
    else:
        evaluation["initialization"] = "ImageNet"
    checkpoint = {
        "schema_version": SCHEMA_VERSION, "architecture": "mobilenet_v2",
        "classes": list(CLASSES), "image_size": IMAGE_SIZE,
        "trained_at": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "evaluation": evaluation,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in selected_state.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = args.output.with_suffix(".metrics.json")
    # Publish the checkpoint atomically so a concurrent startup sees a complete version.
    for target, write in (
        (report, lambda path: path.write_text(
            json.dumps({"evaluation": evaluation, "history": history,
                        "selected_validation_loss": selected_loss}, indent=2) + "\n", encoding="utf-8"
        )),
        (args.output, lambda path: torch.save(checkpoint, path)),
    ):
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            write(temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {args.output} and {report}", flush=True)
    print(json.dumps(evaluation, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--groups", type=Path, help="CSV mapping relative image paths to patient IDs")
    parser.add_argument("--output", type=Path, default=Path("artifacts/brain_tumor_model.pth"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--from-scratch", action="store_true", help="Skip ImageNet download")
    args = parser.parse_args()
    if args.fine_tune_epochs is None:
        args.fine_tune_epochs = 0 if args.from_scratch else 8
    if min(args.epochs, args.batch_size) < 1 or min(args.fine_tune_epochs, args.workers) < 0:
        parser.error("epochs and batch size must be positive; fine-tune epochs and workers cannot be negative")
    if args.output.suffix.lower() != ".pth":
        parser.error("--output must end in .pth")
    try:
        train(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
