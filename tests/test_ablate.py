"""scripts/ablate.py 的单元测试：单变量变体、配置产物与结果汇总。"""

from __future__ import annotations

import csv
import importlib.util
import json
import pathlib
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "ablate_script", ROOT / "scripts" / "ablate.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ablate = _load_script()


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _seed_results(root, variant="shaping_beta_0", crossing=True):
    directory = root / variant
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "eval.json").write_text(json.dumps({
        "aggregate": {"n_seeds": 3, "success_rate_mean": 0.87,
                      "success_rate_std": 0.02, "mean_return_mean": 3.0,
                      "crash_rate_mean": 0.12},
    }, ensure_ascii=False), encoding="utf-8")
    _write_csv(directory / "summary.csv",
               ["episode", "seed", "return", "success", "steps", "crashed", "track_id"],
               [[0, 0, 3.0, "True", 3, "False", ""],
                [1, 0, 3.0, "False", 3, "True", ""]])
    ys = [(0, 0.1), (1, 0.5), (2, 0.8)] if crossing else [(0, 0.1), (1, 0.2)]
    _write_csv(directory / "metrics.csv", ["episode", "eval_success_rate"], ys)
    return directory


# ------------------------------ 基础工具 ------------------------------


@pytest.mark.parametrize("text,expected", [("0", (0,)), ("0,1,2", (0, 1, 2)), (" 3 , 1 ", (3, 1))])
def test_parse_seeds(text, expected):
    assert ablate._parse_seeds(text) == expected


@pytest.mark.parametrize("text", ["", "0,,1", "a", "-1", "01", "1,1"])
def test_parse_seeds_rejects_invalid(text):
    with pytest.raises(ValueError):
        ablate._parse_seeds(text)


def test_slug():
    assert ablate._slug("shaping_beta=0") == "shaping_beta_0"
    assert ablate._slug("a/b c") == "a_b_c"
    assert ablate._slug("###") == "variant"


@pytest.mark.parametrize(
    "text,expected",
    [("0", 0), ("1", 1), ("0.5", 0.5), ("true", True), ("straight", "straight")],
)
def test_parse_value(text, expected):
    assert ablate._parse_value(text) == expected


def test_set_path():
    cfg = {"reward": {"shaping_beta": 1.0}}
    ablate._set_path(cfg, ["reward", "shaping_beta"], 0)
    assert cfg["reward"]["shaping_beta"] == 0


def test_set_path_rejects_unknown_leaf():
    with pytest.raises(ValueError, match="不是已有配置字段"):
        ablate._set_path({"reward": {}}, ["reward", "nope"], 1)


def test_set_path_rejects_non_mapping_segment():
    with pytest.raises(ValueError, match="不是配置段"):
        ablate._set_path({"seed": 0}, ["seed", "x"], 1)


# ------------------------------ build_variants ------------------------------


def test_build_variants_shaping_switch():
    base = json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG))
    variants = ablate.build_variants(base, "reward.shaping_beta", [0, 1])
    assert [v["name"] for v in variants] == ["shaping_beta_0", "shaping_beta_1"]
    assert variants[0]["config"]["reward"]["shaping_beta"] == 0
    assert variants[1]["config"]["reward"]["shaping_beta"] == 1
    assert base["reward"]["shaping_beta"] == 1.0  # 入参未被修改


def test_build_variants_rejects_invalid_value():
    base = json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG))
    with pytest.raises(ValueError, match="shaping_beta"):
        ablate.build_variants(base, "reward.shaping_beta", [0.5])


def test_build_variants_rejects_unknown_path():
    with pytest.raises(ValueError, match="不是已有配置字段"):
        ablate.build_variants({"seed": 0, "reward": {}}, "reward.unknown", [1])


def test_build_variants_rejects_empty_or_duplicate_values():
    base = json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG))
    with pytest.raises(ValueError, match="values 不能为空"):
        ablate.build_variants(base, "reward.shaping_beta", [])
    with pytest.raises(ValueError, match="变体名冲突"):
        ablate.build_variants(base, "reward.shaping_beta", [1, 1])


def test_build_variants_rejects_malformed_variable():
    with pytest.raises(ValueError, match="点分配置路径"):
        ablate.build_variants({"a": 1}, "a..b", [1])


# ------------------------------ write_variants ------------------------------


def test_write_variants_creates_configs_and_commands(tmp_path):
    base = json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG))
    variants = ablate.build_variants(base, "reward.shaping_beta", [0, 1])
    report = ablate.write_variants(variants, (0, 1), tmp_path / "ablation")
    assert report["n_variants"] == 2
    assert report["seeds"] == [0, 1]
    assert len(report["variants"][0]["seeds"]) == 2
    assert (tmp_path / "ablation" / "commands.json").is_file()

    configs = sorted((tmp_path / "ablation" / "configs").rglob("*.yaml"))
    assert len(configs) == 4
    for path in configs:
        cfg = ablate.config_utils.load_config(path)
        seed = int(path.stem.split("_")[1])
        assert cfg["seed"] == seed
        expected_beta = 0 if "shaping_beta_0" in path.parts else 1
        assert cfg["reward"]["shaping_beta"] == expected_beta


def test_write_variants_commands_use_relative_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    variants = ablate.build_variants(
        json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG)),
        "reward.shaping_beta", [0])
    report = ablate.write_variants(variants, (0,), "results/ablation")
    commands = report["variants"][0]["seeds"][0]["commands"]
    assert all("results/ablation" in cmd for cmd in commands)
    assert all(":\\" not in cmd and "D:/" not in cmd and "C:/" not in cmd for cmd in commands)
    assert commands[0].startswith("python scripts/train.py --config ")
    assert "python scripts/evaluate.py --episodes 100" in commands[1]
    assert "--checkpoint checkpoints/shaping_beta_0/seed_0/best.pt" in commands[1]
    assert "--seeds 0" in commands[1]


def test_commands_json_has_no_absolute_paths(tmp_path):
    variants = ablate.build_variants(
        json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG)),
        "reward.shaping_beta", [0])
    ablate.write_variants(variants, (0,), tmp_path / "ablation")
    text = (tmp_path / "ablation" / "commands.json").read_text(encoding="utf-8")
    assert ":\\" not in text and "D:/" not in text and "C:/" not in text
    assert json.loads(text)["out_dir"] == "ablation"


def test_write_variants_rejects_empty_inputs(tmp_path):
    with pytest.raises(ValueError, match="variants 不能为空"):
        ablate.write_variants([], (0,), tmp_path)
    variants = ablate.build_variants(
        json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG)),
        "reward.shaping_beta", [0])
    with pytest.raises(ValueError, match="seeds 不能为空"):
        ablate.write_variants(variants, (), tmp_path)


# --------------------------- 回合明细类型转换 ---------------------------


def test_to_bool():
    assert ablate._to_bool("True") is True
    assert ablate._to_bool("False") is False
    assert ablate._to_bool("0") is False
    assert ablate._to_bool(False) is False


def test_episode_records_coerces_csv_strings():
    rows = [
        {"return": "3.0", "success": "False", "steps": "3", "crashed": "True"},
        {"return": "2.0", "success": "True", "steps": "", "crashed": "False"},
    ]
    records = ablate._episode_records(rows)
    assert records[0] == {"return": 3.0, "success": False, "steps": 3.0, "crashed": True}
    assert records[1]["success"] is True and "steps" not in records[1]


def test_episode_records_rejects_missing_columns():
    with pytest.raises(ValueError, match="缺少 return/success"):
        ablate._episode_records([{"episode": "0"}])


# ------------------------------ collect_results ------------------------------


def test_collect_results_generates_artifacts(tmp_path):
    root = tmp_path / "ablation"
    _seed_results(root)
    _seed_results(root, variant="shaping_beta_1", crossing=False)
    report = ablate.collect_results(root, threshold=0.8)
    assert report["ok"] is True
    # 图表统一由 plot_results.py 生成，ablate 只给可照敲的命令。
    assert report["plot_command"].startswith("python scripts/plot_results.py")
    assert "--threshold 0.8" in report["plot_command"]
    assert pathlib.Path(report["summary_csv"]).is_file()
    assert (root / "ablation.json").is_file()
    disk_text = (root / "ablation.json").read_text(encoding="utf-8")
    assert json.loads(disk_text)["ok"] is True
    assert ":\\" not in disk_text and "D:/" not in disk_text and "C:/" not in disk_text
    assert len(report["eval_summaries"]) == 2
    assert len(report["curves"]) == 2
    assert len(report["episode_summaries"]) == 2


def test_collect_results_threshold_crossing(tmp_path):
    root = tmp_path / "ablation"
    _seed_results(root)
    report = ablate.collect_results(root, threshold=0.8)
    assert report["curves"][0]["crossing"] == 2.0
    rows = list(csv.DictReader((pathlib.Path(report["summary_csv"])).open(encoding="utf-8")))
    assert rows[0]["crossing"] == "2.0"
    assert rows[0]["success_rate_mean"] == "0.87"
    assert rows[0]["crash_rate"] == "0.12"  # 优先用 eval.json 的多种子聚合
    assert rows[0]["source"] == "eval.json"


def test_collect_results_summary_from_episode_records(tmp_path):
    root = tmp_path / "ablation"
    directory = _seed_results(root)
    (directory / "eval.json").unlink()
    report = ablate.collect_results(root)
    row = report["table"][0]
    assert row["source"] == "summary.csv"
    assert row["success_rate_mean"] == 0.5
    assert row["crash_rate"] == 0.5


def test_collect_results_crossing_uses_raw_values(tmp_path):
    root = tmp_path / "ablation"
    _seed_results(root)
    # smooth=3 只影响绘图命令，不改变基于原始 CSV 的首次达标回合数。
    report = ablate.collect_results(root, threshold=0.8, smooth=3)
    assert report["smooth"] == 3
    assert report["curves"][0]["crossing"] == 2.0
    assert "--smooth 3" in report["plot_command"]


def test_collect_results_empty_dir(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    report = ablate.collect_results(root)
    assert report["ok"] is False
    assert report["plot_command"].startswith("python scripts/plot_results.py")
    assert report["summary_csv"] is None
    assert (root / "ablation.json").is_file()


def test_collect_results_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match="结果目录不存在"):
        ablate.collect_results(tmp_path / "nope")


def test_collect_results_ignores_figures_dir(tmp_path):
    root = tmp_path / "ablation"
    _seed_results(root)
    report = ablate.collect_results(root)
    assert ablate.collect_results(root)["curves"] == report["curves"]


# ---------------------------------- CLI ----------------------------------


def test_cli_plan_json(tmp_path, capsys):
    code = ablate.main([
        "--variable", "reward.shaping_beta", "--values", "0,1",
        "--seeds", "0,1", "--out", str(tmp_path / "ablation"), "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["n_variants"] == 2
    assert len(payload["plan"]["seeds"]) == 2


def test_cli_plan_text(tmp_path, capsys):
    assert ablate.main([
        "--variable", "reward.shaping_beta", "--out", str(tmp_path / "ablation"),
    ]) == 0
    assert "variants: 2" in capsys.readouterr().out


def test_cli_results_json(tmp_path, capsys):
    root = tmp_path / "ablation"
    _seed_results(root)
    code = ablate.main(["--results-dir", str(root), "--threshold", "0.8", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"]["ok"] is True
    assert payload["results"]["curves"][0]["crossing"] == 2.0


def test_cli_requires_variable_or_results_dir():
    with pytest.raises(SystemExit) as exc:
        ablate.main([])
    assert exc.value.code == 2


def test_cli_invalid_variable_returns_one(tmp_path, capsys):
    code = ablate.main([
        "--variable", "reward.unknown", "--out", str(tmp_path / "ablation"),
    ])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_empty_results_returns_one(tmp_path, capsys):
    root = tmp_path / "empty"
    root.mkdir()
    assert ablate.main(["--results-dir", str(root)]) == 1
    assert "summary_csv: none" in capsys.readouterr().out


def test_end_to_end_plan_then_collect(tmp_path, capsys):
    out = tmp_path / "ablation"
    assert ablate.main([
        "--variable", "reward.shaping_beta", "--values", "0,1",
        "--seeds", "0", "--out", str(out), "--json",
    ]) == 0
    capsys.readouterr()
    variant = ablate.build_variants(
        json.loads(json.dumps(ablate.config_utils.DEFAULT_CONFIG)),
        "reward.shaping_beta", [0])[0]["name"]
    _seed_results(out, variant=variant)
    assert ablate.main(["--results-dir", str(out), "--threshold", "0.8", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"]["curves"][0]["crossing"] == 2.0
