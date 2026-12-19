"""logger.py 单元测试：CSV/JSONL 写入、字段校验与生命周期。"""

from __future__ import annotations

import csv
import json

import pytest

from racetrack_rl.utils.logger import MetricsLogger, TRAIN_LOG_FIELDS


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_writes_csv_and_jsonl_with_stable_header(tmp_path):
    log_dir = tmp_path / "run0"
    with MetricsLogger(log_dir) as logger:
        logger.log(
            {
                "episode": 0,
                "step": 10,
                "return": 1.5,
                "success": False,
                "epsilon": 1.0,
                "seed": 0,
                "track_id": "直道",
            }
        )
        logger.log(
            {
                "episode": 1,
                "step": 20,
                "return": 100.25,
                "success": True,
                "epsilon": 0.9,
                "seed": 0,
                "track_id": "直道",
            }
        )

    csv_path = log_dir / "metrics.csv"
    jsonl_path = log_dir / "metrics.jsonl"
    assert csv_path.exists()
    assert jsonl_path.exists()
    assert logger.csv_path == csv_path
    assert logger.jsonl_path == jsonl_path

    fieldnames, rows = _read_csv(csv_path)
    assert fieldnames == list(TRAIN_LOG_FIELDS)
    assert len(rows) == 2
    assert rows[0]["episode"] == "0"
    assert rows[0]["success"] == "False"
    assert rows[0]["track_id"] == "直道"
    assert rows[0]["loss"] == ""  # 未提供的字段写空串
    assert rows[1]["return"] == "100.25"
    assert rows[1]["success"] == "True"

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records[0] == {
        "episode": 0,
        "step": 10,
        "return": 1.5,
        "success": False,
        "epsilon": 1.0,
        "seed": 0,
        "track_id": "直道",
    }
    assert "loss" not in records[0]
    assert records[1]["return"] == 100.25


def test_none_written_as_empty_csv_and_null_jsonl(tmp_path):
    log_dir = tmp_path / "run1"
    with MetricsLogger(log_dir) as logger:
        logger.log({"episode": 0, "return": None, "success": True, "loss": None})

    _, rows = _read_csv(log_dir / "metrics.csv")
    assert rows[0]["return"] == ""
    assert rows[0]["loss"] == ""

    record = json.loads(
        (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["return"] is None
    assert record["loss"] is None


def test_unknown_field_raises_and_does_not_write_partial_row(tmp_path):
    log_dir = tmp_path / "run2"
    with MetricsLogger(log_dir) as logger:
        with pytest.raises(ValueError, match="bogus"):
            logger.log({"episode": 0, "bogus": 1})
        logger.log({"episode": 1, "return": 2.0})

    _, rows = _read_csv(log_dir / "metrics.csv")
    assert len(rows) == 1
    assert rows[0]["episode"] == "1"
    lines = (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_log_many(tmp_path):
    log_dir = tmp_path / "run3"
    with MetricsLogger(log_dir) as logger:
        logger.log_many(
            [{"episode": i, "return": float(i)} for i in range(3)]
        )
    _, rows = _read_csv(log_dir / "metrics.csv")
    assert [r["episode"] for r in rows] == ["0", "1", "2"]
    lines = (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3


def test_header_written_without_records(tmp_path):
    log_dir = tmp_path / "run4"
    with MetricsLogger(log_dir):
        pass
    fieldnames, rows = _read_csv(log_dir / "metrics.csv")
    assert fieldnames == list(TRAIN_LOG_FIELDS)
    assert rows == []
    assert (log_dir / "metrics.jsonl").read_text(encoding="utf-8") == ""


def test_custom_fieldnames_and_formats(tmp_path):
    csv_dir = tmp_path / "csv_only"
    logger = MetricsLogger(
        csv_dir,
        fieldnames=("episode", "return"),
        filename="eval",
        write_jsonl=False,
    )
    logger.log({"episode": 0, "return": 3.0})
    logger.close()
    assert logger.jsonl_path is None
    assert logger.csv_path == csv_dir / "eval.csv"
    fieldnames, rows = _read_csv(logger.csv_path)
    assert fieldnames == ["episode", "return"]
    assert rows == [{"episode": "0", "return": "3.0"}]

    jsonl_dir = tmp_path / "jsonl_only"
    logger = MetricsLogger(
        jsonl_dir, fieldnames=("episode",), filename="eval", write_csv=False
    )
    logger.log({"episode": 5})
    logger.close()
    assert logger.csv_path is None
    assert logger.jsonl_path == jsonl_dir / "eval.jsonl"
    assert json.loads(logger.jsonl_path.read_text(encoding="utf-8")) == {"episode": 5}


def test_invalid_constructor_arguments(tmp_path):
    with pytest.raises(ValueError):
        MetricsLogger(tmp_path / "a", write_csv=False, write_jsonl=False)
    with pytest.raises(ValueError):
        MetricsLogger(tmp_path / "b", fieldnames=())
    with pytest.raises(ValueError):
        MetricsLogger(tmp_path / "c", fieldnames=("episode", "episode"))


def test_log_after_close_and_double_close(tmp_path):
    logger = MetricsLogger(tmp_path / "run5")
    logger.log({"episode": 0})
    logger.close()
    logger.close()  # 幂等
    with pytest.raises(RuntimeError):
        logger.log({"episode": 1})


def test_numpy_like_scalar_serialized_in_jsonl(tmp_path):
    class Scalar:
        def __init__(self, value):
            self._value = value

        def item(self):
            return self._value

    log_dir = tmp_path / "run6"
    with MetricsLogger(log_dir) as logger:
        logger.log({"episode": 0, "return": Scalar(1.25)})
    record = json.loads(
        (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["return"] == 1.25
