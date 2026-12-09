"""Repository paths for third_party Pi3 and HOT3D toolkit."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"
PI3_ROOT = THIRD_PARTY / "Pi3"
HOT3D_TOOLKIT = THIRD_PARTY / "hot3d" / "hot3d"


def ensure_third_party_paths() -> None:
    for path in (PI3_ROOT, HOT3D_TOOLKIT):
        if not path.is_dir():
            raise RuntimeError(
                f"Missing dependency checkout: {path}\n"
                "Run: git submodule update --init --recursive"
            )
    pi3 = str(PI3_ROOT)
    hot3d = str(HOT3D_TOOLKIT)
    if pi3 not in sys.path:
        sys.path.insert(0, pi3)
    if hot3d not in sys.path:
        sys.path.insert(0, hot3d)


def prepend_repo_root() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)