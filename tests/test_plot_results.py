"""scripts/plot_results.py 的单元测试：CSV 发现、图表生成与 CLI 输出。"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "plot_results_script", ROOT / "scripts" / "plot_results.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


plot_results = _load_script()


def _write_csv(path, header=("episode", "eval_success_rate"), rows=((0, 0.1), (1, 0.5), (2, 0.8))):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_results(tmp_path, names=("no_shaping", "shaping")):
    results = tmp_path / "results"
    for idx, name in enumerate(names):
        _write_csv(results / name / "summary.csv",
                   rows=((0, 0.1 + idx * 0.2), (1, 0.5 + idx * 0.2), (2, 0.8 + idx * 0.1)))
    return results


# ------------------------------ discover_csvs ------------------------------


def test_discover_csvs_sorted_and_recursive(tmp_path):
    results = _make_results(tmp_path)
    found = plot_results.discover_csvs(results)
    assert [p.name for p in found] == ["summary.csv", "summary.csv"]
    assert found[0].parent.name == "no_shaping"
    assert found[1].parent.name == "shaping"


def test_discover_csvs_excludes_out_dir(tmp_path):
    results = _make_results(tmp_path)
    _write_csv(results / "figures" / "report.csv")
    found = plot_results.discover_csvs(results, exclude_dir=results / "figures")
    assert all("figures" not in p.parts for p in found)
    assert len(found) == 2


def test_discover_csvs_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="结果目录不存在"):
        plot_results.discover_csvs(tmp_path / "nope")


def test_curve_label_uses_relative_path(tmp_path):
    results = tmp_path / "results"
    path = _write_csv(results / "dqn_shaping" / "summary.csv")
    assert plot_results.curve_label(path, results) == "dqn_shaping_summary"
    root_csv = _write_csv(results / "overall.csv")
    assert plot_results.curve_label(root_csv, results) == "overall"


# -------------------------------- generate --------------------------------


def test_generate_writes_curves_and_comparison(tmp_path):
    results = _make_results(tmp_path)
    report = plot_results.generate(results, threshold=0.8)
    assert report["ok"] is True
    assert len(report["curves"]) == 2
    assert pathlib.Path(report["comparison"]).is_file()
    for curve in report["curves"]:
        assert pathlib.Path(curve["png"]).is_file()
        assert curve["points"] == 3
    assert report["out_dir"] == str(results / "figures")
    assert report["metric"] == plot_results.DEFAULT_METRIC
    assert report["x"] == plot_results.DEFAULT_X


def test_generate_threshold_crossing(tmp_path):
    results = _make_results(tmp_path, names=("single",))
    report = plot_results.generate(results, threshold=0.8)
    assert report["curves"][0]["crossing"] == 2.0
    assert report["comparison"] is None


def test_generate_no_threshold_has_no_crossing(tmp_path):
    results = _make_results(tmp_path, names=("single",))
    report = plot_results.generate(results)
    assert report["curves"][0]["crossing"] is None
    assert report["threshold"] is None


def test_generate_custom_out_dir_and_metric(tmp_path):
    results = tmp_path / "results"
    _write_csv(results / "exp" / "summary.csv",
              header=("step", "return"), rows=((0, 1.0), (1, 2.0)))
    out = tmp_path / "figs"
    report = plot_results.generate(results, out, x="step", metric="return")
    assert report["ok"] is True
    assert pathlib.Path(report["curves"][0]["png"]).parent == out.resolve()
    assert (out / "exp_summary_curve.png").is_file()


def test_generate_skips_csv_without_metric_column(tmp_path):
    results = _make_results(tmp_path, names=("a",))
    _write_csv(results / "b" / "other.csv",
               header=("episode", "loss"), rows=((0, 0.5),))
    report = plot_results.generate(results)
    assert len(report["curves"]) == 1
    assert len(report["skipped"]) == 1
    assert report["skipped"][0]["csv"].endswith("other.csv")
    assert report["ok"] is True


def test_generate_skips_csv_without_valid_points(tmp_path):
    results = tmp_path / "results"
    _write_csv(results / "empty" / "summary.csv", rows=())
    report = plot_results.generate(results)
    assert report["curves"] == []
    assert report["skipped"][0]["reason"].startswith("无有效的")
    assert report["ok"] is False


def test_generate_skips_malformed_csv(tmp_path):
    results = tmp_path / "results"
    (results / "bad").mkdir(parents=True)
    (results / "bad" / "summary.csv").write_text("episode,episode\n0,1\n", encoding="utf-8")
    report = plot_results.generate(results)
    assert report["curves"] == []
    assert "重复列名" in report["skipped"][0]["reason"]


def test_generate_strict_fails_on_skipped(tmp_path):
    results = _make_results(tmp_path, names=("a",))
    _write_csv(results / "b" / "other.csv",
               header=("episode", "loss"), rows=((0, 0.5),))
    assert plot_results.generate(results)["ok"] is True
    assert plot_results.generate(results, strict=True)["ok"] is False


def test_generate_smooth_is_forwarded(tmp_path):
    results = _make_results(tmp_path, names=("a",))
    report = plot_results.generate(results, smooth=3, threshold=0.8)
    assert report["smooth"] == 3
    assert pathlib.Path(report["curves"][0]["png"]).is_file()


def test_generate_crossing_uses_raw_values(tmp_path):
    results = _make_results(tmp_path, names=("a",))
    report = plot_results.generate(results, smooth=3, threshold=0.8)
    assert report["curves"][0]["crossing"] == 2.0


def test_generate_rejects_bad_smooth(tmp_path):
    results = _make_results(tmp_path, names=("a",))
    with pytest.raises(ValueError, match="window"):
        plot_results.generate(results, smooth=0)


# ---------------------------------- CLI ----------------------------------


def test_cli_json_output(tmp_path, capsys):
    results = _make_results(tmp_path)
    code = plot_results.main(["--results-dir", str(results), "--threshold", "0.8", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["threshold"] == 0.8
    assert len(payload["curves"]) == 2


def test_cli_text_output(tmp_path, capsys):
    results = _make_results(tmp_path, names=("a",))
    assert plot_results.main(["--results-dir", str(results)]) == 0
    text = capsys.readouterr().out
    assert "curves:" in text and "status: ok" in text


def test_cli_missing_dir_returns_one(tmp_path, capsys):
    assert plot_results.main(["--results-dir", str(tmp_path / "nope"), "--json"]) == 1
    assert capsys.readouterr().out == ""


def test_cli_strict_exit_code(tmp_path, capsys):
    results = _make_results(tmp_path, names=("a",))
    _write_csv(results / "b" / "other.csv",
               header=("episode", "loss"), rows=((0, 0.5),))
    assert plot_results.main(["--results-dir", str(results), "--strict"]) == 1
    assert "skipped:" in capsys.readouterr().out


def test_script_runs_without_pythonpath(tmp_path):
    """以脚本方式直接运行（仓库根不在 sys.path）时仍能导入 racetrack_rl。"""
    results = _make_results(tmp_path, names=("a",))
    env = {"PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    import os
    full_env = dict(os.environ)
    full_env.update(env)
    full_env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "plot_results.py"),
         "--results-dir", str(results), "--json"],
        capture_output=True, text=True, env=full_env, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True
