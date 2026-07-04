from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def require_path(path: Path, kind: str) -> None:
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"Expected file: {path}")
    if kind == "dir" and not path.is_dir():
        raise FileNotFoundError(f"Expected directory: {path}")


def pattern_size(config: dict[str, Any]) -> tuple[int, int]:
    return int(config["pattern_cols"]), int(config["pattern_rows"])
