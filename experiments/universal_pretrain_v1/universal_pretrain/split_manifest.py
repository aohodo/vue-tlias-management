"""Frozen source-level splits for the isolated universal-pretraining experiment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class RecordSplit:
    name: str
    train_record_ids: Tuple[int, ...]
    val_record_ids: Tuple[int, ...]
    test_record_ids: Tuple[int, ...]

    def validate(self, expected_records: int | None = None) -> None:
        parts = {
            "train": set(self.train_record_ids),
            "val": set(self.val_record_ids),
            "test": set(self.test_record_ids),
        }
        if parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"]:
            raise ValueError(f"Overlapping record ids in {self.name}")
        flattened = self.train_record_ids + self.val_record_ids + self.test_record_ids
        if len(set(flattened)) != len(flattened):
            raise ValueError(f"Duplicate record ids in {self.name}")
        if expected_records is not None:
            expected = set(range(1, expected_records + 1))
            actual = set(flattened)
            if actual != expected:
                raise ValueError(
                    f"Manifest coverage mismatch; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}"
                )

    def ids(self, split: str, zero_based: bool = False) -> Tuple[int, ...]:
        key = split.lower()
        if key == "train":
            ids = self.train_record_ids
        elif key in {"val", "validation"}:
            ids = self.val_record_ids
        elif key == "test":
            ids = self.test_record_ids
        else:
            raise ValueError(f"Unknown split: {split}")
        return tuple(i - 1 for i in ids) if zero_based else ids

    def as_dict(self) -> Dict[str, Tuple[int, ...]]:
        return {
            "train": self.train_record_ids,
            "val": self.val_record_ids,
            "test": self.test_record_ids,
        }


# Exact result of the legacy SSED EOG split:
# person_num=54, seed=3407, ratios=0.8/0.1/0.1.
SSED_EOG_SEED_3407_8_1_1 = RecordSplit(
    name="SSED_EOG_SEED_3407_8_1_1",
    train_record_ids=(
        1, 3, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18,
        20, 21, 22, 23, 24, 27, 28, 29, 30, 31, 32, 33,
        35, 36, 37, 38, 39, 40, 42, 43, 44, 47, 48, 49,
        50, 51, 52, 53, 54,
    ),
    val_record_ids=(19, 26, 34, 45, 46),
    test_record_ids=(2, 4, 11, 12, 25, 41),
)
SSED_EOG_SEED_3407_8_1_1.validate(expected_records=54)


def get_ssed_manifest(name: str = "SSED_EOG_SEED_3407_8_1_1") -> RecordSplit:
    if name != SSED_EOG_SEED_3407_8_1_1.name:
        raise ValueError(f"Unsupported SSED manifest: {name}")
    return SSED_EOG_SEED_3407_8_1_1
