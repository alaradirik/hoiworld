from __future__ import annotations

import unittest

import numpy as np

from preprocess.core.chunking import make_chunks
from preprocess.core.scale import estimate_pi3_scale
from preprocess.core.task_sampling import (
    ALL_TASKS,
    assign_training_task,
    assign_task_for_chunk,
)


class ChunkingTests(unittest.TestCase):
    def test_overlapping_windows(self):
        chunks = make_chunks(list(range(200)), chunk_frames=92, overlap=16)
        self.assertEqual([c[0] for c in chunks], [0, 76, 152])
        self.assertEqual([len(c) for c in chunks], [92, 92, 48])


class ScaleTests(unittest.TestCase):
    def test_median_scale(self):
        local = np.zeros((2, 2, 3), dtype=np.float64)
        local[..., 2] = 2.0
        mask = np.ones((2, 2), dtype=bool)
        verts = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=float)
        scale, info = estimate_pi3_scale(
            local, mask, [verts], np.eye(3), 2, 2, min_samples=1,
        )
        self.assertAlmostEqual(scale, 0.5)
        self.assertEqual(info["reason"], "gt_geometry")


class TaskSamplingTests(unittest.TestCase):
    def test_fixed_modes(self):
        self.assertEqual(
            assign_task_for_chunk(0, "stem", "scene_hands"),
            "scene_hands",
        )

    def test_paper_distribution(self):
        counts = {t: 0 for t in ALL_TASKS}
        for i in range(10_000):
            task = assign_training_task(f"chunk_{i}", seed=42)
            counts[task] += 1
        total = sum(counts.values())
        self.assertAlmostEqual(counts["hands_objects"] / total, 0.10, delta=0.02)
        self.assertAlmostEqual(counts["scene_hands"] / total, 0.45, delta=0.02)
        self.assertAlmostEqual(counts["scene_objects"] / total, 0.45, delta=0.02)

    def test_paper_deterministic(self):
        a = assign_training_task("P0009_seq_0003", 0)
        b = assign_training_task("P0009_seq_0003", 0)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()