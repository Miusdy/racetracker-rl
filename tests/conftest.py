"""pytest 公共夹具：无显示环境设置与可记录调用的奖励桩。"""

from __future__ import annotations

import os

import pytest

# 测试在无显示环境运行：必须在导入 pygame 之前设置
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")


class DummyReward:
    """满足 RewardFunction 最小契约的测试桩：记录 reset 与 compute 调用。"""

    def __init__(self) -> None:
        self.reset_tracks: list[object] = []
        self.calls: list[dict[str, object]] = []

    def reset(self, track) -> None:
        self.reset_tracks.append(track)

    def compute(self, obs, action, next_obs, terminated, truncated, info):
        self.calls.append(
            {
                "obs": obs,
                "action": action,
                "next_obs": next_obs,
                "terminated": terminated,
                "truncated": truncated,
                "info": dict(info),
            }
        )
        return 0.0, {"zero": 0.0}


@pytest.fixture
def dummy_reward() -> DummyReward:
    return DummyReward()
