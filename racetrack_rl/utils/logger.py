"""训练与评估指标记录：同时写出 CSV（便于绘图/表格）与 JSONL（便于逐条回放）。

按 ``AGENTS.md`` §5 与 §8：指标通过本模块写入 CSV/JSONL，不依赖 ``print``；
``TRAIN_LOG_FIELDS`` 给出训练日志的标准字段集合。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, TextIO, Union

# 训练日志字段（AGENTS.md §8）：episode、step、return、success、epsilon、loss、
# eval_success_rate、track_id、seed；DQN 额外记录 q_mean 与 target_syncs。
TRAIN_LOG_FIELDS: tuple[str, ...] = (
    "episode",
    "step",
    "return",
    "success",
    "epsilon",
    "loss",
    "eval_success_rate",
    "track_id",
    "seed",
    "q_mean",
    "target_syncs",
)


class MetricsLogger:
    """指标记录器：每个 run 一个目录，写入 ``<filename>.csv`` 与 ``<filename>.jsonl``。

    使用方式::

        with MetricsLogger(run_dir) as logger:
            logger.log({"episode": 0, "step": 100, "return": 1.5, "success": False})

    CSV 采用固定表头（默认 ``TRAIN_LOG_FIELDS``），缺失字段写空串，未知字段抛
    ``ValueError``，保证下游脚本读到的列结构稳定；JSONL 只记录实际传入的字段。
    CSV 中 ``None`` 写成空串，避免出现 ``"None"`` 字样。
    同名文件以覆盖方式打开（每个 run 使用独立目录）。
    """

    def __init__(
        self,
        log_dir: Union[str, Path],
        fieldnames: Optional[Sequence[str]] = None,
        *,
        filename: str = "metrics",
        write_csv: bool = True,
        write_jsonl: bool = True,
    ) -> None:
        if not write_csv and not write_jsonl:
            raise ValueError("write_csv 与 write_jsonl 不能同时为 False")
        names = tuple(TRAIN_LOG_FIELDS if fieldnames is None else fieldnames)
        if not names:
            raise ValueError("fieldnames 不能为空")
        if len(set(names)) != len(names):
            raise ValueError("fieldnames 不能包含重复字段")
        self.fieldnames: tuple[str, ...] = names
        self._fields_set = set(names)

        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.log_dir: Path = directory
        self._closed = False

        self.csv_path: Optional[Path] = None
        self._csv_file: Optional[TextIO] = None
        self._csv_writer: Optional[csv.DictWriter] = None
        if write_csv:
            self.csv_path = directory / f"{filename}.csv"
            self._csv_file = self.csv_path.open("w", encoding="utf-8", newline="")
            self._csv_writer = csv.DictWriter(
                self._csv_file,
                fieldnames=list(names),
                restval="",
                extrasaction="raise",
            )
            self._csv_writer.writeheader()
            self._csv_file.flush()

        self.jsonl_path: Optional[Path] = None
        self._jsonl_file: Optional[TextIO] = None
        if write_jsonl:
            self.jsonl_path = directory / f"{filename}.jsonl"
            self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")

    def log(self, metrics: Mapping[str, Any]) -> None:
        """追加一条指标记录；键必须是 ``fieldnames`` 的子集。"""
        if self._closed:
            raise RuntimeError("MetricsLogger 已关闭，不能继续写入")
        if not isinstance(metrics, Mapping):
            raise TypeError(
                f"metrics 必须是映射，收到 {type(metrics).__name__}"
            )
        unknown = sorted(set(metrics.keys()) - self._fields_set)
        if unknown:
            raise ValueError(
                f"未知日志字段: {', '.join(map(str, unknown))}；"
                f"允许字段为: {', '.join(self.fieldnames)}"
            )

        if self._csv_writer is not None and self._csv_file is not None:
            row = {
                key: _csv_cell(metrics.get(key)) for key in self.fieldnames
            }
            self._csv_writer.writerow(row)
            self._csv_file.flush()

        if self._jsonl_file is not None:
            record = dict(metrics)
            self._jsonl_file.write(
                json.dumps(record, ensure_ascii=False, default=_json_default) + "\n"
            )
            self._jsonl_file.flush()

    def log_many(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """依次记录多条指标。"""
        for row in rows:
            self.log(row)

    def flush(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
        if self._jsonl_file is not None:
            self._jsonl_file.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None

    def __enter__(self) -> "MetricsLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, TypeError):
            pass
    return value


def _json_default(obj: Any) -> Any:
    """让 JSONL 序列化更宽容：支持 Path 与 numpy 标量。"""
    if isinstance(obj, Path):
        return str(obj)
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, TypeError):
            pass
    raise TypeError(
        f"JSONL 无法序列化类型 {type(obj).__name__}: {obj!r}"
    )
