"""racetrack_rl.utils.plotting 的单元测试：CSV 读取、数值处理与出图。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import pytest

from racetrack_rl.utils import plotting


def _rows(xs=(0, 1, 2, 3), ys=(0.1, 0.4, 0.7, 0.9)):
    return [
        {"episode": str(x), "eval_success_rate": str(y), "return": str(y * 10)}
        for x, y in zip(xs, ys)
    ]


def _write_csv(path: Path, header, rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if header is not None:
            writer.writerow(header)
        writer.writerows(rows)
    return path


def test_uses_agg_backend():
    assert matplotlib.get_backend().lower() == "agg"


# ------------------------------ load_csv ------------------------------


def test_load_csv_reads_rows(tmp_path):
    path = _write_csv(tmp_path / "summary.csv",
                      ["episode", "eval_success_rate"], [[0, 0.1], [1, 0.9]])
    assert plotting.load_csv(path) == [
        {"episode": "0", "eval_success_rate": "0.1"},
        {"episode": "1", "eval_success_rate": "0.9"},
    ]


def test_load_csv_empty_table_returns_empty(tmp_path):
    path = _write_csv(tmp_path / "empty.csv", ["episode", "return"], [])
    assert plotting.load_csv(path) == []


def test_load_csv_rejects_missing_header(tmp_path):
    path = _write_csv(tmp_path / "noheader.csv", None, [])
    with pytest.raises(ValueError, match="缺少表头"):
        plotting.load_csv(path)


def test_load_csv_rejects_duplicate_columns(tmp_path):
    path = _write_csv(tmp_path / "dup.csv", ["episode", "episode"], [[0, 1]])
    with pytest.raises(ValueError, match="重复列名"):
        plotting.load_csv(path)


def test_load_csv_rejects_extra_cells(tmp_path):
    path = _write_csv(tmp_path / "extra.csv", ["episode"], [[0, 1]])
    with pytest.raises(ValueError, match="字段数超出表头"):
        plotting.load_csv(path)


def test_load_csv_missing_cell_becomes_empty_string(tmp_path):
    path = _write_csv(tmp_path / "short.csv", ["episode", "return"], [[0]])
    assert plotting.load_csv(path) == [{"episode": "0", "return": ""}]


# --------------------------- 数值辅助函数 ---------------------------


@pytest.mark.parametrize(
    "window,expected",
    [
        (1, [1.0, 2.0, 3.0]),
        (2, [1.0, 1.5, 2.5]),
        (3, [1.0, 1.5, 2.0]),
        (10, [1.0, 1.5, 2.0]),
    ],
)
def test_moving_average(window, expected):
    assert plotting.moving_average([1.0, 2.0, 3.0], window) == expected


@pytest.mark.parametrize("window", [0, -1, 1.5, True, "3"])
def test_moving_average_rejects_invalid_window(window):
    with pytest.raises(ValueError, match="window"):
        plotting.moving_average([1.0], window)


def test_numeric_column_skips_empty_by_default():
    rows = [{"v": "1"}, {"v": ""}, {"v": None}, {"v": "3"}]
    assert plotting.numeric_column(rows, "v") == [1.0, 3.0]


def test_numeric_column_rejects_empty_when_required():
    with pytest.raises(ValueError, match="为空"):
        plotting.numeric_column([{"v": ""}], "v", skip_empty=False)


def test_numeric_column_rejects_missing_key():
    with pytest.raises(KeyError, match="缺少列"):
        plotting.numeric_column([{"other": "1"}], "v")


def test_numeric_column_rejects_non_numeric():
    with pytest.raises(ValueError, match="无法解析为数值"):
        plotting.numeric_column([{"v": "abc"}], "v")


def test_numeric_column_rejects_bool():
    with pytest.raises(ValueError, match="布尔值"):
        plotting.numeric_column([{"v": True}], "v")


@pytest.mark.parametrize(
    "ys,threshold,expected",
    [
        ([0.1, 0.5, 0.8, 0.9], 0.8, 2),
        ([0.1, 0.2], 0.8, None),
        ([0.9, 0.1], 0.8, 0),
    ],
)
def test_threshold_crossing(ys, threshold, expected):
    xs = list(range(len(ys)))
    assert plotting.threshold_crossing(xs, ys, threshold) == expected


def test_threshold_crossing_checks_alignment():
    with pytest.raises(ValueError, match="长度必须一致"):
        plotting.threshold_crossing([0, 1], [0.5], 0.8)


def test_threshold_crossing_rejects_bool():
    with pytest.raises(ValueError, match="threshold"):
        plotting.threshold_crossing([0], [1.0], True)


def test_xy_skips_rows_with_empty_cells():
    rows = [
        {"episode": "0", "y": "0.1"},
        {"episode": "", "y": "0.2"},
        {"episode": "2", "y": ""},
        {"episode": "3", "y": "0.4"},
    ]
    assert plotting.xy(rows, "episode", "y") == ([0.0, 3.0], [0.1, 0.4])


def test_xy_rejects_missing_column():
    with pytest.raises(KeyError, match="缺少列"):
        plotting.xy([{"episode": "0"}], "episode", "y")


# ------------------------------ 绘图函数 ------------------------------


def test_plot_curve_creates_png(tmp_path):
    out = tmp_path / "nested" / "curve.png"
    result = plotting.plot_curve(_rows(), x="episode", y="eval_success_rate", output=out)
    assert result == out
    assert out.is_file() and out.stat().st_size > 0
    assert out.read_bytes().startswith(b"\x89PNG")


def test_plot_comparison_multiple_series(tmp_path):
    out = tmp_path / "comparison.png"
    result = plotting.plot_comparison(
        [("no shaping", _rows()), ("shaping", _rows(ys=(0.2, 0.6, 0.85, 0.95)))],
        x="episode", y="eval_success_rate", output=out,
        title="shaping ablation", smooth_window=2, threshold=0.8,
    )
    assert result.is_file() and result.stat().st_size > 0


def test_plot_comparison_rejects_empty_series(tmp_path):
    with pytest.raises(ValueError, match="series 不能为空"):
        plotting.plot_comparison([], x="episode", y="y", output=tmp_path / "a.png")


def test_plot_comparison_rejects_curve_without_points(tmp_path):
    rows = [{"episode": "", "y": ""}]
    with pytest.raises(ValueError, match="没有可用的"):
        plotting.plot_comparison([("empty", rows)], x="episode", y="y",
                                 output=tmp_path / "a.png")


def test_plot_comparison_rejects_bad_threshold(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        plotting.plot_comparison([("a", _rows())], x="episode",
                                 y="eval_success_rate",
                                 output=tmp_path / "a.png", threshold="0.8")


def test_plot_comparison_closes_figures(tmp_path):
    import matplotlib.pyplot as plt

    before = len(plt.get_fignums())
    for idx in range(3):
        plotting.plot_curve(_rows(), x="episode", y="eval_success_rate",
                            output=tmp_path / f"c{idx}.png")
    assert len(plt.get_fignums()) == before


def test_plot_seed_summary(tmp_path):
    groups = [
        ("no shaping", {"success_rate_mean": 0.62, "success_rate_std": 0.05}),
        ("shaping", {"success_rate_mean": 0.87, "success_rate_std": 0.03}),
    ]
    out = plotting.plot_seed_summary(groups, output=tmp_path / "seeds.png",
                                     threshold=0.8)
    assert out.is_file() and out.stat().st_size > 0


def test_plot_seed_summary_without_std(tmp_path):
    out = plotting.plot_seed_summary(
        [("single", {"success_rate_mean": 0.9})],
        output=tmp_path / "seeds.png", metric="success_rate",
    )
    assert out.is_file()


def test_plot_seed_summary_rejects_missing_mean():
    with pytest.raises(KeyError, match="success_rate_mean"):
        plotting.plot_seed_summary([("a", {})], output="unused.png")


def test_plot_seed_summary_rejects_empty_groups():
    with pytest.raises(ValueError, match="groups 不能为空"):
        plotting.plot_seed_summary([], output="unused.png")


def test_plot_seed_summary_rejects_empty_mean():
    with pytest.raises(ValueError, match="为空"):
        plotting.plot_seed_summary([("a", {"success_rate_mean": ""})],
                                    output="unused.png")


def test_csv_roundtrip_into_plot(tmp_path):
    path = _write_csv(tmp_path / "summary.csv",
                      ["episode", "eval_success_rate"],
                      [[0, 0.1], [1, 0.5], [2, 0.8]])
    rows = plotting.load_csv(path)
    out = plotting.plot_curve(rows, x="episode", y="eval_success_rate",
                             output=tmp_path / "curve.png")
    xs, ys = plotting.xy(rows, "episode", "eval_success_rate")
    assert plotting.threshold_crossing(xs, ys, 0.8) == 2.0
    assert out.is_file()
