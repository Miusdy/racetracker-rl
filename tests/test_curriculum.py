"""Unit tests for the curriculum scheduler."""
import pytest

from racetrack_rl.curriculum import CurriculumConfig, CurriculumManager


def test_config_validation():
    with pytest.raises(ValueError):
        CurriculumConfig(stages=[])
    with pytest.raises(ValueError):
        CurriculumConfig(stages=["easy", "easy"])
    with pytest.raises(ValueError):
        CurriculumConfig(success_threshold=1.5)
    with pytest.raises(ValueError):
        CurriculumConfig(min_evals_per_stage=0)
    with pytest.raises(ValueError):
        CurriculumConfig(min_episodes_per_stage=-1)


def test_select_and_deterministic_transitions():
    mgr = CurriculumManager(
        CurriculumConfig(
            stages=["straight", "easy", "medium", "hard"],
            success_threshold=0.8,
            min_evals_per_stage=2,
        )
    )
    assert mgr.select(0, None) == "straight"
    assert mgr.current_track_id == "straight"
    # First successful eval is not enough.
    assert mgr.update({"success_rate": 0.8}) is False
    assert mgr.current_stage == "straight"
    # Second consecutive success promotes deterministically.
    assert mgr.update({"success_rate": 0.9}) is True
    assert mgr.current_stage == "easy"
    assert mgr.select(10, {}) == "easy"
    assert [h["stage"] for h in mgr.history] == ["straight", "straight"]


def test_threshold_boundary_and_reset():
    mgr = CurriculumManager(
        CurriculumConfig(
            stages=["straight", "easy"], success_threshold=0.8, min_evals_per_stage=2
        )
    )
    assert mgr.update({"success_rate": 0.8}) is False  # equality promotes streak
    assert mgr.update({"success_rate": 0.7999}) is False  # below resets streak
    assert mgr.consecutive_successes == 0
    assert mgr.update({"success_rate": 0.95}) is False
    assert mgr.update({"success_rate": 1.0}) is True
    assert mgr.current_stage == "easy"


def test_last_stage_never_promotes_and_episode_gate():
    mgr = CurriculumManager(
        CurriculumConfig(
            stages=["straight", "easy"],
            success_threshold=0.5,
            min_evals_per_stage=1,
            min_episodes_per_stage=100,
        )
    )
    assert mgr.update({"success_rate": 1.0, "episodes": 50}) is False
    assert mgr.current_stage == "straight"
    assert mgr.update({"success_rate": 1.0, "episodes": 60}) is True
    assert mgr.current_stage == "easy"
    # Already at the final stage: successes never advance further.
    assert mgr.update({"success_rate": 1.0, "episodes": 100}) is False
    assert mgr.current_stage == "easy"
    assert mgr.is_last_stage
