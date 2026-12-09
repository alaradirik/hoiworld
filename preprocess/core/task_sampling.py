"""Per-chunk control mode assignment (HOIWorld paper §3.4 / supplement A.2)."""

from __future__ import annotations

import hashlib

ALL_TASKS = ("scene_hands", "scene_objects", "hands_objects")

# 50% hand + 50% object among non-joint clips; 10% joint (scene-free).
P_JOINT = 0.10
P_HAND = 0.45
P_OBJECT = 0.45


def assign_training_task(chunk_key: str, seed: int = 0) -> str:
    """
    Deterministic task per chunk: 45% scene_hands, 45% scene_objects,
    10% hands_objects.  Each clip is rendered under exactly one mode.
    """
    digest = hashlib.sha256(f"{seed}:{chunk_key}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / (2**64)
    if u < P_JOINT:
        return "hands_objects"
    if u < P_JOINT + P_HAND:
        return "scene_hands"
    return "scene_objects"


def assign_task_for_chunk(
    chunk_index: int,
    chunk_key: str,
    task_arg: str,
    *,
    task_seed: int = 0,
) -> str:
    if task_arg == "paper":
        return assign_training_task(chunk_key, task_seed)
    if task_arg == "cycle":
        return ALL_TASKS[chunk_index % len(ALL_TASKS)]
    if task_arg not in ALL_TASKS:
        raise ValueError(
            f"Unknown task {task_arg!r}; expected one of {ALL_TASKS}, 'paper', or 'cycle'"
        )
    return task_arg