"""Dataset discovery and leakage controls for class-folder exports."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from .core import CLASSES, IMAGE_EXTENSIONS, image_transform, read_image


class MRISlices(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.transform = image_transform(augment)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label, _ = self.records[index]
        with path.open("rb") as stream:
            image = read_image(stream)
        return self.transform(image), label


def read_groups(path):
    if path is None:
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not {"path", "patient_id"}.issubset(rows.fieldnames):
            raise ValueError("Group manifest requires path and patient_id columns.")
        groups = {}
        for row in rows:
            key = (row["path"] or "").strip().replace("\\", "/")
            patient = (row["patient_id"] or "").strip()
            if not key or not patient or key in groups:
                raise ValueError("Manifest paths must be unique and patient IDs must be nonempty.")
            groups[key] = patient
    return groups


def split_dataset(root: Path, manifest: Path | None, seed: int):
    groups = read_groups(manifest)
    by_digest = defaultdict(list)
    for split in ("Training", "Testing"):
        for label, key in enumerate(CLASSES):
            folder = root / split / key
            if not folder.is_dir():
                raise ValueError(f"Missing dataset folder: {folder}")
            for path in sorted(folder.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                relative = path.relative_to(root).as_posix()
                if groups is not None and relative not in groups:
                    raise ValueError(f"Missing patient ID for {relative}")
                try:
                    with path.open("rb") as stream:
                        image = read_image(stream)
                except (ValueError, OSError) as exc:
                    raise ValueError(f"Invalid dataset image {relative}: {exc}") from exc
                digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
                digest.update(image.tobytes())
                fingerprint = digest.hexdigest()
                group = groups[relative] if groups is not None else fingerprint
                by_digest[fingerprint].append((split, path, label, group))

    # Keep one copy, with test taking precedence. Quarantine contradictory labels.
    partitions = {"Training": [], "Testing": []}
    duplicates, conflicts = 0, 0
    for copies in by_digest.values():
        if len({item[2] for item in copies}) > 1:
            conflicts += len(copies)
            continue
        if groups is not None and len({item[3] for item in copies}) > 1:
            raise ValueError("Identical images have conflicting patient IDs in the manifest.")
        split, path, label, group = next(
            (item for item in copies if item[0] == "Testing"), copies[0]
        )
        duplicates += len(copies) - 1
        partitions[split].append((path, label, group))

    train_pool, test = partitions["Training"], partitions["Testing"]
    test_groups = {record[2] for record in test}
    train_pool = [record for record in train_pool if record[2] not in test_groups]
    purged = len(partitions["Training"]) - len(train_pool)
    labels = [record[1] for record in train_pool]
    group_ids = [record[2] for record in train_pool]
    expected = set(range(len(CLASSES)))
    if set(record[1] for record in test) != expected:
        raise ValueError("Testing needs at least one usable image in every class.")
    for label in expected:
        if len({record[2] for record in train_pool if record[1] == label}) < 2:
            raise ValueError("Training needs at least two distinct groups in every class.")

    folds = min(5, min(labels.count(label) for label in expected), len(set(group_ids)))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    candidates = []
    for train_indices, val_indices in splitter.split(labels, labels, group_ids):
        if {labels[i] for i in train_indices} != expected or {labels[i] for i in val_indices} != expected:
            continue
        # Choose the fold closest to a 20% class-stratified validation split.
        score = sum(
            abs(sum(labels[i] == label for i in val_indices) / labels.count(label) - 0.2)
            for label in expected
        )
        candidates.append((score, train_indices, val_indices))
    if not candidates:
        raise ValueError("Could not create a group-disjoint validation fold with all four classes.")
    _, train_indices, val_indices = min(candidates, key=lambda candidate: candidate[0])
    audit = {
        "split_unit": "patient" if groups is not None else "image",
        "exact_duplicates_removed": duplicates,
        "conflicting_label_images_excluded": conflicts,
        "training_images_removed_for_test_patient_overlap": purged,
    }
    return [train_pool[i] for i in train_indices], [train_pool[i] for i in val_indices], test, audit
