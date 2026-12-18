"""RoboDojo Demo2Trajectory & Training-Split Data Collection Pipeline (v2)."""
from .split_guard import (
    ROBODOJO_42_TASKS,
    TEST_LAYOUT_GROUP,
    TEST_LAYOUT_IDS,
    assert_train_layout,
    build_train_layout_manifest,
    collect_test_layout_hashes,
)

__all__ = [
    "ROBODOJO_42_TASKS",
    "TEST_LAYOUT_GROUP",
    "TEST_LAYOUT_IDS",
    "assert_train_layout",
    "build_train_layout_manifest",
    "collect_test_layout_hashes",
]
