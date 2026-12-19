"""YAML 实验配置的加载、默认值合并与 schema 校验。

按 ``AGENTS.md`` §5 的约定：配置使用 YAML，加载后做 schema 校验与默认值合并；
实验配置必须包含 ``seed``、``reward``、``env``、``agent`` 四个顶层段。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import yaml

REQUIRED_SECTIONS = ("seed", "reward", "env", "agent")

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "reward": {
        "alive_reward": 0.1,
        "forward_coef": 0.5,
        "goal_reward": 100.0,
        "crash_penalty": -10.0,
        "shaping_beta": 1.0,
        "gamma": 0.99,
    },
    "env": {
        "track_id": "straight",
        "action_mode": "discrete5",
        "max_steps": 1000,
        "n_rays": 7,
        "render_mode": None,
        "id": None,
        "factory": None,
        "curriculum_factory": None,
    },
    "agent": {
        "name": "dqn",
        "lr": 3e-4,
        "gamma": 0.99,
        "batch_size": 64,
        "buffer_capacity": 100000,
        "target_update_steps": 1000,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay_steps": 20000,
        "warmup_steps": 1000,
        "hidden_sizes": [128, 128],
        "loss": "huber",
    },
}

_SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "reward": tuple(DEFAULT_CONFIG["reward"].keys()),
    "env": tuple(DEFAULT_CONFIG["env"].keys()),
    "agent": tuple(DEFAULT_CONFIG["agent"].keys()),
}


class ConfigError(ValueError):
    """配置缺字段、含未知字段或取值非法时抛出。"""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并两个映射，返回新字典，不修改入参；列表整体替换而不逐项合并。"""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path: Union[str, Path]) -> dict[str, Any]:
    """读取 YAML 实验配置，补齐默认值并校验后返回。"""
    cfg_path = Path(path)
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 {cfg_path} 不是合法 YAML: {exc}") from exc
    return resolve_config(raw, source=str(cfg_path))


def resolve_config(
    raw: Any, *, source: str = "<mapping>"
) -> dict[str, Any]:
    """校验原始配置的顶层结构，与默认值合并后做 schema 校验。"""
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"{source}: 配置顶层必须是映射，收到 {type(raw).__name__}"
        )

    keys = set(raw.keys())
    missing = [section for section in REQUIRED_SECTIONS if section not in keys]
    if missing:
        raise ConfigError(
            f"{source}: 缺少必需配置段: {', '.join(missing)}"
        )
    unknown = sorted(keys - set(REQUIRED_SECTIONS), key=str)
    if unknown:
        raise ConfigError(
            f"{source}: 未知顶层配置段: {', '.join(map(str, unknown))}"
        )

    cfg = deep_merge(DEFAULT_CONFIG, raw)
    validate_config(cfg, source=source)
    return cfg


def validate_config(cfg: Mapping[str, Any], *, source: str = "<config>") -> None:
    """对已合并默认值的完整配置做类型与范围校验。"""
    if not isinstance(cfg, Mapping):
        raise ConfigError(f"{source}: 配置必须是映射")

    unknown_top = sorted(set(cfg.keys()) - set(REQUIRED_SECTIONS), key=str)
    if unknown_top:
        raise ConfigError(
            f"{source}: 未知顶层配置段: {', '.join(map(str, unknown_top))}"
        )

    _validate_seed(cfg, source)
    _validate_reward(cfg, source)
    _validate_env(cfg, source)
    _validate_agent(cfg, source)

    reward_gamma = cfg["reward"]["gamma"]
    agent_gamma = cfg["agent"]["gamma"]
    if abs(float(reward_gamma) - float(agent_gamma)) > 1e-12:
        raise ConfigError(
            f"{source}: reward.gamma ({reward_gamma}) 必须与 "
            f"agent.gamma ({agent_gamma}) 一致，否则势能塑形不保持最优策略"
        )


def _validate_section(
    cfg: Mapping[str, Any], section: str, source: str
) -> Mapping[str, Any]:
    if section not in cfg:
        raise ConfigError(f"{source}: 缺少必需配置段: {section}")
    value = cfg[section]
    if not isinstance(value, Mapping):
        raise ConfigError(
            f"{source}: 配置段 {section} 必须是映射，收到 {type(value).__name__}"
        )
    unknown = sorted(set(value.keys()) - set(_SECTION_KEYS[section]), key=str)
    if unknown:
        raise ConfigError(
            f"{source}: 配置段 {section} 含未知字段: "
            + ", ".join(f"{section}.{k}" for k in unknown)
        )
    missing = [k for k in _SECTION_KEYS[section] if k not in value]
    if missing:
        raise ConfigError(
            f"{source}: 配置段 {section} 缺少字段: "
            + ", ".join(f"{section}.{k}" for k in missing)
        )
    return value


def _validate_seed(cfg: Mapping[str, Any], source: str) -> None:
    if "seed" not in cfg:
        raise ConfigError(f"{source}: 缺少必需配置段: seed")
    seed = cfg["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError(f"{source}: seed 必须是非负整数，收到 {seed!r}")
    if seed < 0:
        raise ConfigError(f"{source}: seed 必须是非负整数，收到 {seed!r}")


def _validate_reward(cfg: Mapping[str, Any], source: str) -> None:
    sec = _validate_section(cfg, "reward", source)
    _check_number(sec, "reward", "alive_reward", source, min_value=0.0)
    _check_number(sec, "reward", "forward_coef", source, min_value=0.0)
    _check_number(sec, "reward", "goal_reward", source)
    _check_number(sec, "reward", "crash_penalty", source, max_value=0.0)
    _check_number(sec, "reward", "shaping_beta", source)
    if float(sec["shaping_beta"]) not in (0.0, 1.0):
        raise ConfigError(
            f"{source}: reward.shaping_beta 必须为 0 或 1，收到 {sec['shaping_beta']!r}"
        )
    _check_number(sec, "reward", "gamma", source, min_value=0.0, max_value=1.0)


def _validate_env(cfg: Mapping[str, Any], source: str) -> None:
    sec = _validate_section(cfg, "env", source)
    _check_str(sec, "env", "track_id", source, non_empty=True)
    _check_choice(
        sec, "env", "action_mode", source, {"discrete5", "continuous"}
    )
    _check_int(sec, "env", "max_steps", source, min_value=1)
    n_rays = _check_int(sec, "env", "n_rays", source, min_value=3)
    if n_rays % 2 == 0:
        raise ConfigError(
            f"{source}: env.n_rays 必须为奇数（需包含正前方向射线），收到 {n_rays}"
        )
    _check_choice(
        sec, "env", "render_mode", source, {None, "human", "rgb_array"}
    )
    for key in ("id", "factory", "curriculum_factory"):
        value = sec.get(key)
        if value is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ConfigError(
                f"{source}: env.{key} 必须是非空字符串或 null，收到 {value!r}"
            )


def _validate_agent(cfg: Mapping[str, Any], source: str) -> None:
    sec = _validate_section(cfg, "agent", source)
    _check_str(sec, "agent", "name", source, non_empty=True)
    _check_number(sec, "agent", "lr", source, min_value=0.0, exclusive_min=True)
    _check_number(sec, "agent", "gamma", source, min_value=0.0, max_value=1.0)
    _check_int(sec, "agent", "batch_size", source, min_value=1)
    _check_int(sec, "agent", "buffer_capacity", source, min_value=1)
    _check_int(sec, "agent", "target_update_steps", source, min_value=1)
    eps_start = _check_number(
        sec, "agent", "eps_start", source, min_value=0.0, max_value=1.0
    )
    eps_end = _check_number(
        sec, "agent", "eps_end", source, min_value=0.0, max_value=1.0
    )
    if eps_end > eps_start:
        raise ConfigError(
            f"{source}: agent.eps_end ({eps_end}) 不能大于 agent.eps_start ({eps_start})"
        )
    _check_int(sec, "agent", "eps_decay_steps", source, min_value=0)
    _check_int(sec, "agent", "warmup_steps", source, min_value=0)
    hidden = sec["hidden_sizes"]
    if not isinstance(hidden, list) or not hidden:
        raise ConfigError(
            f"{source}: agent.hidden_sizes 必须是非空正整数列表，收到 {hidden!r}"
        )
    for idx, width in enumerate(hidden):
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ConfigError(
                f"{source}: agent.hidden_sizes[{idx}] 必须是正整数，收到 {width!r}"
            )
    _check_choice(sec, "agent", "loss", source, {"huber", "mse"})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_int(
    sec: Mapping[str, Any],
    section: str,
    key: str,
    source: str,
    *,
    min_value: Optional[int] = None,
) -> int:
    value = sec.get(key)
    name = f"{section}.{key}"
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{source}: {name} 必须是整数，收到 {value!r}")
    if min_value is not None and value < min_value:
        raise ConfigError(
            f"{source}: {name} 必须 >= {min_value}，收到 {value!r}"
        )
    return value


def _check_number(
    sec: Mapping[str, Any],
    section: str,
    key: str,
    source: str,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    exclusive_min: bool = False,
) -> float:
    value = sec.get(key)
    name = f"{section}.{key}"
    if not _is_number(value):
        raise ConfigError(f"{source}: {name} 必须是数值，收到 {value!r}")
    number = float(value)
    if min_value is not None:
        if exclusive_min and number <= min_value:
            raise ConfigError(
                f"{source}: {name} 必须 > {min_value}，收到 {value!r}"
            )
        if not exclusive_min and number < min_value:
            raise ConfigError(
                f"{source}: {name} 必须 >= {min_value}，收到 {value!r}"
            )
    if max_value is not None and number > max_value:
        raise ConfigError(
            f"{source}: {name} 必须 <= {max_value}，收到 {value!r}"
        )
    return number


def _check_str(
    sec: Mapping[str, Any],
    section: str,
    key: str,
    source: str,
    *,
    non_empty: bool,
) -> str:
    value = sec.get(key)
    name = f"{section}.{key}"
    if not isinstance(value, str) or (non_empty and not value.strip()):
        raise ConfigError(f"{source}: {name} 必须是非空字符串，收到 {value!r}")
    return value


def _check_choice(
    sec: Mapping[str, Any],
    section: str,
    key: str,
    source: str,
    allowed: set,
) -> Any:
    value = sec.get(key)
    name = f"{section}.{key}"
    try:
        valid = value in allowed
    except TypeError:  # 列表/字典等不可哈希值
        valid = False
    if not valid:
        allowed_text = ", ".join(sorted(repr(v) for v in allowed))
        raise ConfigError(
            f"{source}: {name} 取值必须是 {{{allowed_text}}} 之一，收到 {value!r}"
        )
    return value
