"""CSV / JSONL training loggers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class CSVLogger:
    """Append rows to a CSV file with a stable header."""

    def __init__(self, path: str | Path, fieldnames: list[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fieldnames)
        self._writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        filtered = {key: row.get(key, "") for key in self.fieldnames}
        self._writer.writerow(filtered)
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class JSONLLogger:
    """Write one JSON object per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "JSONLLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
