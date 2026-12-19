"""Curriculum learning scheduler for track difficulty progression."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_STAGES: tuple[str, ...] = ("straight", "easy", "medium", "hard")


@dataclass
class CurriculumConfig:
    """Configuration of the staged curriculum."""

    stages: list[str] = field(default_factory=lambda: list(DEFAULT_STAGES))
    success_threshold: float = 0.8
    min_evals_per_stage: int = 2
    min_episodes_per_stage: int = 0

    def __post_init__(self) -> None:
        self.stages = list(self.stages)
        if not self.stages:
            raise ValueError("curriculum must contain at least one stage")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("curriculum stages must be unique")
        if any(not isinstance(s, str) or not s for s in self.stages):
            raise ValueError("curriculum stages must be non-empty strings")
        if not 0.0 <= float(self.success_threshold) <= 1.0:
            raise ValueError("success_threshold must be in [0, 1]")
        if int(self.min_evals_per_stage) < 1:
            raise ValueError("min_evals_per_stage must be >= 1")
        if int(self.min_episodes_per_stage) < 0:
            raise ValueError("min_episodes_per_stage must be >= 0")
        self.success_threshold = float(self.success_threshold)
        self.min_evals_per_stage = int(self.min_evals_per_stage)
        self.min_episodes_per_stage = int(self.min_episodes_per_stage)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "CurriculumConfig":
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class CurriculumManager:
    """Deterministic stage scheduler driven by periodic evaluation results.

    ``select`` returns the track id for the current stage; ``update`` consumes
    evaluation statistics and advances the stage once the success threshold is
    met for ``min_evals_per_stage`` consecutive evaluations (and, if
    configured, after ``min_episodes_per_stage`` training episodes).
    """

    def __init__(
        self,
        config: CurriculumConfig | None = None,
        stages: list[str] | tuple[str, ...] | None = None,
        success_threshold: float | None = None,
        min_evals_per_stage: int | None = None,
        min_episodes_per_stage: int | None = None,
    ) -> None:
        cfg = config or CurriculumConfig()
        overrides: dict[str, Any] = {}
        if stages is not None:
            overrides["stages"] = list(stages)
        if success_threshold is not None:
            overrides["success_threshold"] = success_threshold
        if min_evals_per_stage is not None:
            overrides["min_evals_per_stage"] = min_evals_per_stage
        if min_episodes_per_stage is not None:
            overrides["min_episodes_per_stage"] = min_episodes_per_stage
        if overrides:
            cfg = CurriculumConfig(
                stages=overrides.get("stages", cfg.stages),
                success_threshold=overrides.get("success_threshold", cfg.success_threshold),
                min_evals_per_stage=overrides.get("min_evals_per_stage", cfg.min_evals_per_stage),
                min_episodes_per_stage=overrides.get(
                    "min_episodes_per_stage", cfg.min_episodes_per_stage
                ),
            )
        self.config = cfg
        self.stage_idx = 0
        self.consecutive_successes = 0
        self.total_evals = 0
        self.total_evals_in_stage = 0
        self.episodes_in_stage = 0
        self.history: list[dict[str, Any]] = []

    @property
    def stages(self) -> list[str]:
        return list(self.config.stages)

    @property
    def current_stage(self) -> str:
        return self.config.stages[self.stage_idx]

    @property
    def current_track_id(self) -> str:
        return self.current_stage

    @property
    def is_last_stage(self) -> bool:
        return self.stage_idx >= len(self.config.stages) - 1

    @property
    def is_complete(self) -> bool:
        return self.is_last_stage and self.consecutive_successes >= self.config.min_evals_per_stage

    def select(self, episode: int, eval_stats: dict[str, Any] | float | None = None) -> str:
        """Return the track id for the current stage (does not mutate state)."""
        del episode, eval_stats
        return self.current_stage

    def update(self, eval_stats: dict[str, Any] | float) -> bool:
        """Consume one evaluation result; return True if the stage advanced."""
        if isinstance(eval_stats, dict):
            if "success_rate" not in eval_stats:
                raise ValueError("eval_stats must contain 'success_rate'")
            rate = float(eval_stats["success_rate"])
            episodes = int(eval_stats.get("episodes", 0))
        else:
            rate = float(eval_stats)
            episodes = 0
        self.total_evals += 1
        self.total_evals_in_stage += 1
        self.episodes_in_stage += episodes
        if rate >= self.config.success_threshold:
            self.consecutive_successes += 1
        else:
            self.consecutive_successes = 0

        promoted = False
        stage = self.current_stage
        if (
            not self.is_last_stage
            and self.consecutive_successes >= self.config.min_evals_per_stage
            and self.episodes_in_stage >= self.config.min_episodes_per_stage
        ):
            promoted = True
            self.stage_idx += 1
            self.consecutive_successes = 0
            self.total_evals_in_stage = 0
            self.episodes_in_stage = 0
        self.history.append(
            {
                "eval_index": self.total_evals,
                "stage": stage,
                "success_rate": rate,
                "episodes": episodes,
                "promoted": promoted,
                "next_stage": self.current_stage,
            }
        )
        return promoted

    def state_dict(self) -> dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "consecutive_successes": self.consecutive_successes,
            "total_evals": self.total_evals,
            "total_evals_in_stage": self.total_evals_in_stage,
            "episodes_in_stage": self.episodes_in_stage,
            "config": {
                "stages": list(self.config.stages),
                "success_threshold": self.config.success_threshold,
                "min_evals_per_stage": self.config.min_evals_per_stage,
                "min_episodes_per_stage": self.config.min_episodes_per_stage,
            },
        }
