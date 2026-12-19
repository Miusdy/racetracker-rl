"""config.py 单元测试：默认值合并、schema 校验与错误信息。"""

from __future__ import annotations

import pytest

from racetrack_rl.utils.config import (
    ConfigError,
    DEFAULT_CONFIG,
    deep_merge,
    load_config,
    resolve_config,
    validate_config,
)


def _raw() -> dict:
    return {"seed": 0, "reward": {}, "env": {}, "agent": {}}


def _raw_with(section: str, key: str, value) -> dict:
    raw = _raw()
    raw[section][key] = value
    return raw


def test_minimal_config_fills_defaults():
    cfg = resolve_config(_raw())
    assert cfg["seed"] == 0
    assert cfg["reward"] == DEFAULT_CONFIG["reward"]
    assert cfg["env"] == DEFAULT_CONFIG["env"]
    assert cfg["agent"] == DEFAULT_CONFIG["agent"]


def test_nested_partial_override_merges_defaults():
    raw = _raw()
    raw["seed"] = 2
    raw["reward"]["shaping_beta"] = 0
    raw["env"]["track_id"] = "hard"
    raw["env"]["n_rays"] = 5
    raw["agent"]["lr"] = 1e-4
    raw["agent"]["hidden_sizes"] = [256, 256]

    cfg = resolve_config(raw)

    assert cfg["seed"] == 2
    assert cfg["reward"]["shaping_beta"] == 0
    assert cfg["reward"]["goal_reward"] == DEFAULT_CONFIG["reward"]["goal_reward"]
    assert cfg["env"]["track_id"] == "hard"
    assert cfg["env"]["n_rays"] == 5
    assert cfg["env"]["max_steps"] == DEFAULT_CONFIG["env"]["max_steps"]
    assert cfg["agent"]["lr"] == pytest.approx(1e-4)
    assert cfg["agent"]["hidden_sizes"] == [256, 256]
    assert cfg["agent"]["batch_size"] == DEFAULT_CONFIG["agent"]["batch_size"]


def test_result_does_not_alias_defaults():
    cfg = resolve_config(_raw())
    cfg["agent"]["hidden_sizes"].append(512)
    cfg["reward"]["goal_reward"] = -1.0
    assert DEFAULT_CONFIG["agent"]["hidden_sizes"] == [128, 128]
    assert DEFAULT_CONFIG["reward"]["goal_reward"] == 100.0


def test_deep_merge_returns_new_nested_structures():
    base = {"a": {"b": 1, "c": [1, 2]}, "s": 1}
    override = {"a": {"b": 2, "d": 3, "c": [9]}, "t": 4}

    merged = deep_merge(base, override)

    assert merged == {"a": {"b": 2, "c": [9], "d": 3}, "s": 1, "t": 4}
    merged["a"]["c"].append(10)
    assert base == {"a": {"b": 1, "c": [1, 2]}, "s": 1}
    assert override == {"a": {"b": 2, "d": 3, "c": [9]}, "t": 4}


def test_default_config_is_valid():
    validate_config(DEFAULT_CONFIG)


def test_validate_config_direct_call_checks_top_level():
    cfg = dict(DEFAULT_CONFIG)
    cfg["extra"] = 1
    with pytest.raises(ConfigError, match="未知顶层配置段: extra"):
        validate_config(cfg)

    incomplete = dict(DEFAULT_CONFIG)
    del incomplete["agent"]
    with pytest.raises(ConfigError, match="agent"):
        validate_config(incomplete)


def test_load_config_from_yaml(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text(
        "seed: 1\n"
        "reward:\n"
        "  shaping_beta: 0\n"
        "env:\n"
        "  track_id: medium\n"
        "agent:\n"
        "  lr: 0.0001\n",
        encoding="utf-8",
    )

    cfg = load_config(path)

    assert cfg["seed"] == 1
    assert cfg["reward"]["shaping_beta"] == 0
    assert cfg["env"]["track_id"] == "medium"
    assert cfg["agent"]["lr"] == pytest.approx(1e-4)
    assert cfg["agent"]["gamma"] == pytest.approx(0.99)


def test_load_config_invalid_yaml_syntax(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("seed: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(path)


def test_load_config_non_mapping_top_level(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="映射"):
        load_config(path)


def test_load_config_empty_file(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="映射"):
        load_config(path)


@pytest.mark.parametrize("missing", ["seed", "reward", "env", "agent"])
def test_missing_required_section(missing):
    raw = _raw()
    del raw[missing]
    with pytest.raises(ConfigError, match=missing):
        resolve_config(raw)


def test_unknown_top_level_section():
    raw = _raw()
    raw["seeed"] = 1
    with pytest.raises(ConfigError, match="未知顶层配置段: seeed"):
        resolve_config(raw)


def test_unknown_nested_field():
    raw = _raw()
    raw["reward"]["alive"] = 0.2
    with pytest.raises(ConfigError, match=r"reward\.alive"):
        resolve_config(raw)


def test_section_must_be_mapping():
    raw = _raw()
    raw["reward"] = 5
    with pytest.raises(ConfigError, match="reward"):
        resolve_config(raw)


@pytest.mark.parametrize(
    "seed_value",
    ["0", 1.0, True, None, -1],
)
def test_invalid_seed(seed_value):
    raw = _raw()
    raw["seed"] = seed_value
    with pytest.raises(ConfigError, match="seed"):
        resolve_config(raw)


@pytest.mark.parametrize(
    "section,key,value,needle",
    [
        ("reward", "shaping_beta", 0.5, r"reward\.shaping_beta"),
        ("reward", "shaping_beta", 2, r"reward\.shaping_beta"),
        ("reward", "gamma", 1.2, r"reward\.gamma"),
        ("reward", "alive_reward", -0.1, r"reward\.alive_reward"),
        ("reward", "forward_coef", -0.1, r"reward\.forward_coef"),
        ("reward", "crash_penalty", 1.0, r"reward\.crash_penalty"),
        ("reward", "alive_reward", "0.1", r"reward\.alive_reward"),
        ("env", "max_steps", 0, r"env\.max_steps"),
        ("env", "max_steps", 10.0, r"env\.max_steps"),
        ("env", "n_rays", 6, r"env\.n_rays"),
        ("env", "n_rays", 1, r"env\.n_rays"),
        ("env", "action_mode", "discrete4", r"env\.action_mode"),
        ("env", "render_mode", "ansi", r"env\.render_mode"),
        ("env", "render_mode", [1], r"env\.render_mode"),
        ("env", "track_id", "", r"env\.track_id"),
        ("agent", "lr", 0, r"agent\.lr"),
        ("agent", "lr", -1e-4, r"agent\.lr"),
        ("agent", "batch_size", 0, r"agent\.batch_size"),
        ("agent", "buffer_capacity", 0, r"agent\.buffer_capacity"),
        ("agent", "target_update_steps", 0, r"agent\.target_update_steps"),
        ("agent", "eps_start", 1.2, r"agent\.eps_start"),
        ("agent", "eps_end", -0.1, r"agent\.eps_end"),
        ("agent", "eps_decay_steps", -1, r"agent\.eps_decay_steps"),
        ("agent", "warmup_steps", -1, r"agent\.warmup_steps"),
        ("agent", "hidden_sizes", [], r"agent\.hidden_sizes"),
        ("agent", "hidden_sizes", "128", r"agent\.hidden_sizes"),
        ("agent", "hidden_sizes", [128, 0], r"agent\.hidden_sizes\[1\]"),
        ("agent", "hidden_sizes", [128, True], r"agent\.hidden_sizes\[1\]"),
        ("agent", "loss", "l1", r"agent\.loss"),
    ],
)
def test_invalid_field_values(section, key, value, needle):
    raw = _raw_with(section, key, value)
    with pytest.raises(ConfigError, match=needle):
        resolve_config(raw)


def test_eps_end_cannot_exceed_eps_start():
    raw = _raw()
    raw["agent"]["eps_start"] = 0.1
    raw["agent"]["eps_end"] = 0.2
    with pytest.raises(ConfigError, match=r"agent\.eps_end"):
        resolve_config(raw)


def test_shaping_gamma_must_match_agent_gamma():
    raw = _raw()
    raw["reward"]["gamma"] = 0.95
    raw["agent"]["gamma"] = 0.99
    with pytest.raises(ConfigError, match="一致"):
        resolve_config(raw)


def test_gamma_match_accepts_equal_values():
    raw = _raw()
    raw["reward"]["gamma"] = 0.95
    raw["agent"]["gamma"] = 0.95
    cfg = resolve_config(raw)
    assert cfg["reward"]["gamma"] == 0.95
    assert cfg["agent"]["gamma"] == 0.95


def test_optional_env_factory_fields():
    raw = _raw()
    raw["env"].update({
        "id": "CartPole-v1",
        "factory": "pkg.mod:make_env",
        "curriculum_factory": "pkg.mod:make_curriculum",
    })
    cfg = resolve_config(raw)
    assert cfg["env"]["id"] == "CartPole-v1"
    assert cfg["env"]["factory"] == "pkg.mod:make_env"
    assert cfg["env"]["curriculum_factory"] == "pkg.mod:make_curriculum"

    bad = _raw_with("env", "factory", "")
    with pytest.raises(ConfigError, match=r"env\.factory"):
        resolve_config(bad)
