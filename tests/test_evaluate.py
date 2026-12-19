"""scripts/evaluate.py 的单元测试：工厂加载、固定评测口径与产物。"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_script", ROOT / "scripts" / "evaluate.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluate_script = _load_script()


class ToyEnv:
    """合成环境：固定步数后到达终点，info 含可控的塑形分量与横向偏差。"""

    def __init__(self, seed=0, *, n_steps=3, success=True, shaping=0.2, lateral=0.25):
        self.seed = seed
        self.n_steps = n_steps
        self.success = success
        self.shaping = shaping
        self.lateral = lateral
        self.t = 0
        self.reset_calls = []
        self.closed = False

    def reset(self, seed=None, options=None):
        self.reset_calls.append((seed, options))
        self.t = 0
        return [0.0], {}

    def step(self, action):
        self.t += 1
        done = self.t >= self.n_steps
        info = {
            "reward_components": {
                "alive": 0.1, "forward": 0.0, "terminal": 0.0,
                "shaping": self.shaping, "total": 1.0 + self.shaping,
            }
        }
        if self.lateral is not None:
            info["lateral"] = self.lateral
        if done:
            info["reached_goal"] = self.success
            if not self.success:
                info["outcome"] = "crash"
                info["crashed"] = True
        return [0.0], 1.0 + self.shaping, done, False, info

    def close(self):
        self.closed = True


class ConstantAgent:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint
        self.act_calls = 0

    def act(self, obs, explore=True):
        assert explore is False, "评测必须关闭探索"
        self.act_calls += 1
        return 0


def make_env(seed=0):
    return ToyEnv(seed=seed)


def make_agent(checkpoint=None):
    return ConstantAgent(checkpoint)


# ------------------------------ load_factory ------------------------------


def test_load_factory_resolves_callable():
    factory = evaluate_script.load_factory("json:dumps")
    assert callable(factory)
    assert factory({"a": 1}) == '{"a": 1}'


def test_load_factory_resolves_nested_attribute():
    factory = evaluate_script.load_factory("json:JSONEncoder.encode")
    assert callable(factory)


@pytest.mark.parametrize("spec", ["json", "json:dumps:extra", ":dumps", "json:", "  :  "])
def test_load_factory_rejects_bad_format(spec):
    with pytest.raises(ValueError, match="module:attr"):
        evaluate_script.load_factory(spec)


def test_load_factory_rejects_missing_module():
    with pytest.raises(ValueError, match="无法导入工厂模块"):
        evaluate_script.load_factory("no_such_module_xyz:make_env")


def test_load_factory_rejects_missing_attribute():
    with pytest.raises(ValueError, match="没有属性"):
        evaluate_script.load_factory("json:not_a_real_attribute")


def test_load_factory_rejects_non_callable():
    with pytest.raises(ValueError, match="不是可调用对象"):
        evaluate_script.load_factory("json:__name__")


def test_load_factory_rejects_empty_attribute_segment():
    with pytest.raises(ValueError, match="空的属性段"):
        evaluate_script.load_factory("json:JSONEncoder..encode")


# ------------------------------ parse_seeds ------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [("0", (0,)), ("0,1,2", (0, 1, 2)), (" 3 , 1 ", (3, 1))],
)
def test_parse_seeds(text, expected):
    assert evaluate_script.parse_seeds(text) == expected


@pytest.mark.parametrize("text", ["", "0,,1", "a", "-1", "01", "1,1", "1.5"])
def test_parse_seeds_rejects_invalid(text):
    with pytest.raises(ValueError):
        evaluate_script.parse_seeds(text)


# --------------------------- 奖励与成功判定 ---------------------------


def test_unshaped_reward_removes_shaping():
    info = {"reward_components": {"total": 1.7, "shaping": 0.7}}
    assert evaluate_script.unshaped_reward(1.7, info) == pytest.approx(1.0)


def test_unshaped_reward_without_components_uses_raw_reward():
    assert evaluate_script.unshaped_reward(0.6, {}) == pytest.approx(0.6)
    assert evaluate_script.unshaped_reward(0.6, {"reward_components": {"total": 1.0}}) == 0.6


def test_unshaped_reward_rejects_bad_components():
    with pytest.raises(ValueError, match="不是数值"):
        evaluate_script.unshaped_reward(1.0, {"reward_components": {"total": "x", "shaping": 0.1}})


@pytest.mark.parametrize(
    "info,terminated,truncated,expected",
    [
        ({"reached_goal": True}, True, False, True),
        ({"is_goal": True}, True, False, True),
        ({"success": True}, True, False, True),
        ({"outcome": "goal"}, True, False, True),
        ({"reached_goal": True}, False, True, False),
        ({"outcome": "crash", "crashed": True}, True, False, False),
        ({}, True, False, True),
        ({}, True, True, False),
        ({}, False, False, False),
    ],
)
def test_episode_success(info, terminated, truncated, expected):
    assert evaluate_script.episode_success(info, terminated, truncated) is expected


def test_crashed_from_outcome():
    assert evaluate_script._crashed({"outcome": "collision"}) is True
    assert evaluate_script._crashed({}) is False


# ------------------------------ run_episode ------------------------------


def test_run_episode_uses_unshaped_return():
    env, agent = ToyEnv(), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=7, episode=0)
    assert record["steps"] == 3
    assert record["return"] == pytest.approx(3.0)
    assert record["success"] is True
    assert record["crashed"] is False
    assert record["seed"] == 7 and record["episode"] == 0
    assert agent.act_calls == 3
    assert env.reset_calls == [(7, None)]


def test_run_episode_passes_track_id_via_options():
    env, agent = ToyEnv(), ConstantAgent()
    evaluate_script.run_episode(env, agent, seed=0, episode=0, track_id="hard")
    assert env.reset_calls == [(0, {"track_id": "hard"})]


def test_run_episode_max_steps_forces_truncation():
    env, agent = ToyEnv(n_steps=10), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=0, episode=0, max_steps=2)
    assert record["steps"] == 2
    assert record["success"] is False


def test_run_episode_failure_records_crash():
    env, agent = ToyEnv(success=False), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=0, episode=0)
    assert record["success"] is False
    assert record["crashed"] is True


# ------------------------------ 横向偏差 ------------------------------


def test_run_episode_records_lateral_from_info():
    env, agent = ToyEnv(lateral=0.25), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=0, episode=0)
    assert record["mean_abs_lateral"] == pytest.approx(0.25)
    assert record["max_abs_lateral"] == pytest.approx(0.25)


def test_run_episode_lateral_falls_back_to_last_obs_component():
    class ObsLateralEnv(ToyEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            return [0.0, -0.4], reward, terminated, truncated, info

    env, agent = ObsLateralEnv(lateral=None), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=0, episode=0)
    assert record["mean_abs_lateral"] == pytest.approx(0.4)
    assert record["max_abs_lateral"] == pytest.approx(0.4)


def test_run_episode_lateral_none_when_unavailable():
    class EmptyObsEnv(ToyEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            return [], reward, terminated, truncated, info

    env, agent = EmptyObsEnv(lateral=None), ConstantAgent()
    record = evaluate_script.run_episode(env, agent, seed=0, episode=0)
    assert record["mean_abs_lateral"] is None
    assert record["max_abs_lateral"] is None


def test_lateral_abs_prefers_info_and_rejects_bad_value():
    assert evaluate_script.lateral_abs([0.0, 0.9], {"lateral": 0.3}) == pytest.approx(0.3)
    assert evaluate_script.lateral_abs([0.0, -0.5], {}) == pytest.approx(0.5)
    assert evaluate_script.lateral_abs([0.0, 0.5], {"lateral": "bad"}) is None
    assert evaluate_script.lateral_abs([], {}) is None


# ------------------------------ 多赛道评测 ------------------------------


def test_evaluate_multiple_tracks(tmp_path):
    created = []

    def env_factory(seed=0):
        env = ToyEnv(seed=seed)
        created.append(env)
        return env

    report = evaluate_script.evaluate(
        env_factory, make_agent, episodes=2, seeds=(0,), out_dir=tmp_path / "eval",
        track_ids=["straight", "easy"],
    )
    assert report["protocol"]["track_ids"] == ["straight", "easy"]
    assert report["protocol"]["track_id"] == "straight"
    assert [item["track_id"] for item in report["tracks"]] == ["straight", "easy"]
    assert report["aggregate"] == report["tracks"][0]["aggregate"]
    assert created[0].reset_calls[0][1] == {"track_id": "straight"}
    assert created[1].reset_calls[0][1] == {"track_id": "easy"}
    lines = (tmp_path / "eval" / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 2 * 2  # 表头 + 2 赛道 × 2 回合


def test_evaluate_track_ids_validation(tmp_path):
    for bad in ([], ["  "], [None]):
        with pytest.raises(ValueError, match="track_ids"):
            evaluate_script.evaluate(make_env, make_agent, out_dir=tmp_path / "eval",
                                     track_ids=bad)


def test_evaluate_aggregate_includes_lateral(tmp_path):
    report = evaluate_script.evaluate(make_env, make_agent, episodes=2, seeds=(0, 1),
                                      out_dir=tmp_path / "eval")
    assert report["aggregate"]["mean_abs_lateral_mean"] == pytest.approx(0.25)
    assert report["aggregate"]["max_abs_lateral_mean"] == pytest.approx(0.25)
    assert report["seeds"][0]["summary"]["mean_abs_lateral"] == pytest.approx(0.25)


# -------------------------------- evaluate --------------------------------


def test_evaluate_writes_all_artifacts(tmp_path):
    report = evaluate_script.evaluate(
        make_env, make_agent, episodes=4, seeds=(0, 1), out_dir=tmp_path / "eval",
        checkpoint="ckpt.pt", track_id="straight",
    )
    out = tmp_path / "eval"
    for name in ("eval.json", "summary.csv", "summary.jsonl"):
        assert (out / name).is_file(), name
    assert json.loads((out / "eval.json").read_text(encoding="utf-8")) == report
    header = (out / "summary.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(evaluate_script.EVAL_LOG_FIELDS)
    assert len((out / "summary.csv").read_text(encoding="utf-8").splitlines()) == 9
    assert len((out / "summary.jsonl").read_text(encoding="utf-8").splitlines()) == 8


def test_evaluate_aggregate_and_protocol(tmp_path):
    report = evaluate_script.evaluate(
        make_env, make_agent, episodes=5, seeds=(0, 1, 2), out_dir=tmp_path / "eval",
        checkpoint="best.pt", env_spec="m:env", agent_spec="m:agent",
    )
    assert report["protocol"]["episodes"] == 5
    assert report["protocol"]["seeds"] == [0, 1, 2]
    assert report["protocol"]["checkpoint"] == "best.pt"
    assert report["protocol"]["env_spec"] == "m:env"
    assert "unshaped" in report["protocol"]["reward"]
    assert len(report["seeds"]) == 3
    assert report["seeds"][0]["summary"]["success_rate"] == 1.0
    assert report["aggregate"]["n_seeds"] == 3
    assert report["aggregate"]["success_rate_mean"] == pytest.approx(1.0)
    assert report["aggregate"]["mean_return_mean"] == pytest.approx(3.0)
    assert report["aggregate"]["crash_rate_mean"] == pytest.approx(0.0)


def test_evaluate_with_failures_reports_zero_success(tmp_path):
    def env_factory(seed=0):
        return ToyEnv(seed=seed, success=False)

    report = evaluate_script.evaluate(env_factory, make_agent, episodes=3, seeds=(0,),
                                     out_dir=tmp_path / "eval")
    assert report["seeds"][0]["summary"]["success_rate"] == 0.0
    assert report["seeds"][0]["summary"]["crash_rate"] == 1.0
    assert report["aggregate"]["crash_rate_mean"] == pytest.approx(1.0)


def test_evaluate_closes_env(tmp_path):
    created = []

    def env_factory(seed=0):
        env = ToyEnv(seed=seed)
        created.append(env)
        return env

    evaluate_script.evaluate(env_factory, make_agent, episodes=2, seeds=(0, 1),
                             out_dir=tmp_path / "eval")
    assert len(created) == 2
    assert all(env.closed for env in created)


@pytest.mark.parametrize("episodes", [0, -1, True, 1.5])
def test_evaluate_rejects_bad_episodes(tmp_path, episodes):
    with pytest.raises(ValueError, match="episodes"):
        evaluate_script.evaluate(make_env, make_agent, episodes=episodes,
                                 out_dir=tmp_path / "eval")


def test_evaluate_rejects_empty_seeds(tmp_path):
    with pytest.raises(ValueError, match="seeds 不能为空"):
        evaluate_script.evaluate(make_env, make_agent, seeds=(), out_dir=tmp_path / "eval")


def test_evaluate_wilson_interval_present(tmp_path):
    report = evaluate_script.evaluate(make_env, make_agent, episodes=10, seeds=(0,),
                                      out_dir=tmp_path / "eval")
    summary = report["seeds"][0]["summary"]
    assert summary["success_ci_low"] <= summary["success_rate"] <= summary["success_ci_high"]


# ---------------------------------- CLI ----------------------------------


def test_cli_json(tmp_path, capsys):
    spec = f"{__name__}:make_env"
    agent_spec = f"{__name__}:make_agent"
    code = evaluate_script.main([
        "--env-spec", spec, "--agent-spec", agent_spec,
        "--episodes", "3", "--seeds", "0", "--out", str(tmp_path / "eval"), "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["aggregate"]["success_rate_mean"] == 1.0


def test_cli_text(tmp_path, capsys):
    code = evaluate_script.main([
        "--env-spec", f"{__name__}:make_env",
        "--agent-spec", f"{__name__}:make_agent",
        "--episodes", "2", "--seeds", "0", "--out", str(tmp_path / "eval"),
    ])
    assert code == 0
    assert "success_rate_mean:" in capsys.readouterr().out


def test_cli_default_env_spec_works(tmp_path, capsys):
    code = evaluate_script.main([
        "--agent-spec", f"{__name__}:make_agent",
        "--episodes", "1", "--seeds", "0", "--out", str(tmp_path / "eval"),
    ])
    assert code == 0
    assert "eval_json:" in capsys.readouterr().out


def test_cli_missing_env_spec_returns_one(tmp_path, capsys):
    code = evaluate_script.main([
        "--env-spec", "no_such_module_xyz:make_env",
        "--agent-spec", f"{__name__}:make_agent",
        "--episodes", "1", "--out", str(tmp_path / "eval"),
    ])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_bad_seeds_returns_one(tmp_path, capsys):
    code = evaluate_script.main(["--seeds", "x", "--out", str(tmp_path / "eval")])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_track_ids(tmp_path, capsys):
    code = evaluate_script.main([
        "--env-spec", f"{__name__}:make_env",
        "--agent-spec", f"{__name__}:make_agent",
        "--episodes", "2", "--seeds", "0", "--track-ids", "straight, easy",
        "--out", str(tmp_path / "eval"), "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"]["track_ids"] == ["straight", "easy"]
    assert len(payload["tracks"]) == 2
