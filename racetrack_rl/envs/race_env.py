"""Gymnasium 赛道环境 ``RaceEnv``：观测、动作映射、终止/截断与可选 Pygame 渲染。

接口契约（Background.md §5.2 / AGENTS.md §4）::

    RaceEnv(track, reward_fn, action_mode="discrete5", render_mode=None)
    reset(seed=None, options=None) -> (obs, info)      # options 可含 {"track_id": ...}
    step(action) -> (obs, reward, terminated, truncated, info)

奖励通过构造参数 ``reward_fn`` 注入，本模块不依赖任何奖励实现、智能体或训练代码。
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarConfig, CarState
from .sensors import DEFAULT_RAY_ANGLES_DEG, cast_rays
from .track import Track, TrackProjection, make_track, wrap_angle

# 离散 5 动作 -> (steer, longitudinal)，见 Background.md §4.3
DISCRETE_ACTIONS: np.ndarray = np.array(
    [
        [-1.0, 0.4],  # 0 左转
        [0.0, 0.4],  # 1 直行
        [1.0, 0.4],  # 2 右转
        [0.0, 1.0],  # 3 加速
        [0.0, -0.6],  # 4 刹车
    ],
    dtype=np.float32,
)
DISCRETE_ACTION_NAMES: tuple[str, ...] = ("left", "straight", "right", "accelerate", "brake")

ACTION_MODES: tuple[str, ...] = ("discrete5", "continuous")
RENDER_MODES: tuple[str, ...] = ("human", "rgb_array")

# 渲染配色（RGB）
_BG_COLOR = (244, 246, 249)
_ROAD_COLOR = (78, 82, 92)
_BORDER_COLOR = (250, 250, 250)
_CENTER_COLOR = (255, 205, 60)
_START_COLOR = (46, 204, 113)
_GOAL_COLOR = (231, 76, 60)
_CAR_COLOR = (52, 152, 219)
_CAR_OUTLINE = (20, 40, 60)
_RAY_COLOR = (0, 170, 200)
_TEXT_COLOR = (40, 44, 52)


class RaceEnv(gym.Env):
    """二维赛道赛车环境。

    Parameters
    ----------
    track:
        :class:`~racetrack_rl.envs.track.Track` 实例，或预设赛道 ID（如 ``"straight"``）；
        为 ``None`` 时按 ``track_id`` 构造。
    reward_fn:
        奖励函数对象，须实现 ``reset(track)`` 与
        ``compute(obs, action, next_obs, terminated, truncated, info) -> (reward, components)``。
    action_mode:
        ``"discrete5"``（默认，``Discrete(5)``）或 ``"continuous"``（``Box(-1, 1, (2,))``）。
    render_mode:
        ``None``（默认，不渲染）、``"human"``（Pygame 窗口）或 ``"rgb_array"``（返回 RGB 帧）。
    track_id:
        当 ``track`` 为 ``None`` 时使用的预设赛道 ID，默认 ``"straight"``。
    max_steps:
        每个回合最大步数；超时记为 ``truncated`` 而非 ``terminated``。
    ray_angles_deg:
        相对车头的射线角度（度）；默认 7 条 ``[-90, -60, -30, 0, 30, 60, 90]``。
    max_range:
        射线最大量程（世界单位），观测中除以该值归一化到 ``[0, 1]``。
    finish_threshold:
        沿中心线剩余距离小于等于该阈值即视为到达终点。
    car_config:
        车辆参数 :class:`CarConfig`，默认使用其默认值。
    start_jitter:
        重置时起点横向随机偏移的幅度（世界单位）；默认 0 表示严格从中心线出发。
    projection_window:
        每步投影查询时在上一次线段下标附近搜索的半窗口（线段数）。
    render_size:
        ``"rgb_array"`` 输出分辨率；``"human"`` 窗口大小 ``(宽, 高)``。
    show_rays:
        渲染时是否画出射线。
    """

    metadata: dict[str, Any] = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        track: Track | str | None = None,
        reward_fn: Any = None,
        action_mode: str = "discrete5",
        render_mode: str | None = None,
        *,
        track_id: str = "straight",
        max_steps: int = 1000,
        ray_angles_deg: Any = None,
        max_range: float = 12.0,
        finish_threshold: float = 0.5,
        car_config: CarConfig | None = None,
        start_jitter: float = 0.0,
        projection_window: int = 24,
        render_size: tuple[int, int] = (960, 720),
        show_rays: bool = True,
    ) -> None:
        super().__init__()

        if reward_fn is None or not hasattr(reward_fn, "compute"):
            raise TypeError(
                "RaceEnv 需要注入 reward_fn（实现 reset(track) 与 compute(...)），不能为 None"
            )
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode 必须是 {ACTION_MODES} 之一，收到 {action_mode!r}")
        if render_mode is not None and render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode 必须是 None 或 {RENDER_MODES} 之一，收到 {render_mode!r}")
        if max_steps < 1:
            raise ValueError("max_steps 至少为 1")
        if max_range <= 0:
            raise ValueError("max_range 必须为正")
        if finish_threshold < 0:
            raise ValueError("finish_threshold 不能为负")
        if start_jitter < 0:
            raise ValueError("start_jitter 不能为负")
        if projection_window < 1:
            raise ValueError("projection_window 至少为 1")

        self.reward_fn = reward_fn
        self.action_mode = action_mode
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.max_range = float(max_range)
        self.finish_threshold = float(finish_threshold)
        self.start_jitter = float(start_jitter)
        self.projection_window = int(projection_window)
        self.render_size = (int(render_size[0]), int(render_size[1]))
        self.show_rays = bool(show_rays)

        # 射线配置
        if ray_angles_deg is None:
            self.ray_angles_deg = np.asarray(DEFAULT_RAY_ANGLES_DEG, dtype=np.float64)
        else:
            self.ray_angles_deg = np.asarray(ray_angles_deg, dtype=np.float64).reshape(-1)
        if self.ray_angles_deg.size == 0:
            raise ValueError("ray_angles_deg 不能为空")
        self._n_rays = int(self.ray_angles_deg.size)
        self.obs_dim = self._n_rays + 5

        # 车辆
        self.car_config = car_config if car_config is not None else CarConfig()
        self.car = Car(self.car_config)

        # 解析初始赛道
        if track is None:
            track = make_track(track_id)
        elif isinstance(track, str):
            track = make_track(track)
        elif not isinstance(track, Track):
            raise TypeError("track 必须是 Track 实例、预设赛道 ID 字符串或 None")
        self.track: Track = track
        self.track_id: str = track.name
        self.max_lateral: float = 0.0
        self._apply_track(track)

        # 观测空间：射线 [0,1] + 速度 [0,1] + sin/cos [-1,1] + 距终点 [0,1] + 横向偏移 [-1,1]
        low_tail = [0.0, -1.0, -1.0, 0.0, -1.0]
        high_tail = [1.0, 1.0, 1.0, 1.0, 1.0]
        low = np.concatenate([np.zeros(self._n_rays), np.asarray(low_tail)]).astype(np.float32)
        high = np.concatenate([np.ones(self._n_rays), np.asarray(high_tail)]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        if self.action_mode == "discrete5":
            self.action_space = spaces.Discrete(len(DISCRETE_ACTIONS))
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # 回合运行状态
        self.steps = 0
        self._proj: TrackProjection | None = None
        self._obs: np.ndarray | None = None
        self._episode_over = False
        self._last_ray_distances: np.ndarray | None = None

        # 渲染缓存（仅在使用时才初始化 Pygame）
        self._pygame: Any = None
        self._screen: Any = None
        self._clock: Any = None
        self._surface: Any = None
        self._font: Any = None
        self._view: tuple[float, float, float] | None = None

    # ------------------------------------------------------------------
    # 赛道切换
    # ------------------------------------------------------------------

    def _apply_track(self, track: Track) -> None:
        """应用新赛道并校验车辆尺寸可容纳。"""
        limit = track.half_width - self.car.radius
        if limit <= 0:
            raise ValueError(
                f"赛道宽度 {track.width} 太窄，无法容纳半径 {self.car.radius} 的车辆"
            )
        self.track = track
        self.track_id = track.name
        self.max_lateral = float(limit)
        self._view = None  # 世界坐标到屏幕的变换随赛道变化

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        """重置环境；``options={"track_id": ...}`` 可在回合间切换赛道。"""
        super().reset(seed=seed)
        options = dict(options or {})
        requested_track = options.get("track_id")
        if requested_track is not None and str(requested_track) != self.track.name:
            try:
                new_track = make_track(str(requested_track))
            except KeyError as exc:
                raise ValueError(str(exc)) from exc
            self._apply_track(new_track)

        track = self.track
        start_lat = 0.0
        if self.start_jitter > 0.0:
            start_lat = float(self.np_random.uniform(-self.start_jitter, self.start_jitter))
            start_lat = float(np.clip(start_lat, -self.max_lateral, self.max_lateral))
        start = track.start_position + track.normals[0] * start_lat
        self.car.reset(start[0], start[1], track.start_heading, 0.0)

        self.steps = 0
        self._proj = track.project(start[0], start[1], hint=0, window=None)
        self._episode_over = False
        self._last_ray_distances = None
        self.reward_fn.reset(track)

        obs = self._build_obs()
        self._obs = obs
        info = self._make_info("none", prev_remaining=self._proj.remaining)
        return obs, info

    def step(self, action: Any):
        """执行一步动作，返回 ``(obs, reward, terminated, truncated, info)``。"""
        if self._obs is None or self._proj is None:
            raise RuntimeError("调用 step() 之前必须先调用 reset()")
        if self._episode_over:
            raise RuntimeError("当前回合已结束，请先调用 reset()")

        steer, longitudinal = self._decode_action(action)
        prev_obs = self._obs
        prev_remaining = float(self._proj.remaining)

        self.car.step(steer, longitudinal)
        self.steps += 1
        state = self.car.state
        proj = self.track.project(
            state.x,
            state.y,
            hint=self._proj.index,
            window=self.projection_window,
        )
        self._proj = proj

        on_track = self._is_on_track(proj)
        terminated = False
        truncated = False
        reason = "none"
        if on_track and proj.remaining <= self.finish_threshold:
            terminated, reason = True, "goal"
        elif not on_track:
            terminated, reason = True, "crash"
        elif self.steps >= self.max_steps:
            truncated, reason = True, "timeout"

        next_obs = self._build_obs()
        self._obs = next_obs
        info = self._make_info(reason, prev_remaining=prev_remaining)

        reward, components = self.reward_fn.compute(
            prev_obs, action, next_obs, terminated, truncated, info
        )
        if components is None:
            components = {}
        info["reward_components"] = dict(components)

        self._episode_over = bool(terminated or truncated)
        return next_obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        """渲染一帧；``render_mode=None`` 时返回 ``None``。"""
        if self.render_mode is None:
            return None
        pygame = self._ensure_pygame()
        surface = self._screen if self.render_mode == "human" else self._get_surface()
        self._draw(surface, pygame)
        if self.render_mode == "human":
            pygame.display.flip()
            if self._clock is not None:
                self._clock.tick(self.metadata["render_fps"])
            pygame.event.pump()
            return None
        frame = pygame.surfarray.array3d(surface)  # (W, H, 3)
        return np.transpose(frame, (1, 0, 2)).astype(np.uint8, copy=True)

    def close(self) -> None:
        """释放 Pygame 显示资源（如有）。"""
        if self._pygame is not None:
            pygame = self._pygame
            if pygame.display.get_init():
                pygame.display.quit()
        self._pygame = None
        self._screen = None
        self._clock = None
        self._surface = None
        self._font = None

    # ------------------------------------------------------------------
    # 动作与观测
    # ------------------------------------------------------------------

    def _decode_action(self, action: Any) -> tuple[float, float]:
        """把离散/连续动作解码为 ``(steer, longitudinal)`` 连续控制量。"""
        if self.action_mode == "discrete5":
            raw: Any = action
            if isinstance(raw, np.ndarray):
                if raw.size != 1:
                    raise ValueError(f"离散动作必须是单个整数，收到形状 {raw.shape}")
                raw = raw.reshape(-1)[0]
            # 先校验再转换：仅接受整数类型（Python int / numpy 整数）。
            # 不能用 int(...) 直接转换：小数（如 1.7）会被静默截断成合法动作，
            # 非有限值、布尔、字符串等也应视为无效动作。
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
                raise ValueError(
                    f"离散动作必须为有限整数，收到 {type(raw).__name__}: {raw!r}"
                )
            index = int(raw)
            if not 0 <= index < len(DISCRETE_ACTIONS):
                raise ValueError(
                    f"离散动作越界：{index}，应在 [0, {len(DISCRETE_ACTIONS) - 1}] 内"
                )
            steer, longitudinal = DISCRETE_ACTIONS[index]
            return float(steer), float(longitudinal)

        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (2,):
            raise ValueError(f"连续动作形状必须为 (2,)，收到 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("连续动作包含非有限值")
        if np.any(arr < -1.0 - 1e-6) or np.any(arr > 1.0 + 1e-6):
            raise ValueError(f"连续动作必须在 [-1, 1] 内，收到 {arr}")
        # 顺序：(steer, longitudinal)
        return float(np.clip(arr[0], -1.0, 1.0)), float(np.clip(arr[1], -1.0, 1.0))

    def _is_on_track(self, proj: TrackProjection) -> bool:
        """按“车辆视为半径 car.radius 的圆”的碰撞模型判断是否仍在赛道内。"""
        lateral = abs(proj.lateral)
        if proj.overshoot > 0.0:
            # 起点之前 / 终点之后：按走廊端帽的圆弧距离判断
            return math.hypot(lateral, proj.overshoot) <= self.max_lateral
        return lateral <= self.max_lateral

    def _cast_rays_for(self, center_index: int) -> np.ndarray:
        """在当前车辆位置投射射线，返回未归一化的距离（float32）。"""
        state = self.car.state
        margin = 6.0  # 覆盖最大量程并留出弯道裕量
        window = int(math.ceil((self.max_range + margin) / self.track.spacing)) + 2
        seg_a, seg_b = self.track.local_boundary_segments(center_index, window)
        return cast_rays(
            (state.x, state.y),
            state.psi,
            self.ray_angles_deg,
            self.max_range,
            seg_a,
            seg_b,
        )

    def _build_obs(self) -> np.ndarray:
        """构造 12 维（默认 7 射线）归一化观测，dtype=float32。"""
        assert self._proj is not None
        state = self.car.state
        proj = self._proj
        track = self.track

        rays = self._cast_rays_for(proj.index).astype(np.float32)
        self._last_ray_distances = rays

        heading_error = wrap_angle(state.psi - proj.tangent_angle)
        obs = np.empty(self.obs_dim, dtype=np.float32)
        obs[: self._n_rays] = np.clip(rays / np.float32(self.max_range), 0.0, 1.0)
        obs[self._n_rays] = np.clip(state.v / self.car_config.v_max, 0.0, 1.0)
        obs[self._n_rays + 1] = np.float32(np.clip(math.sin(heading_error), -1.0, 1.0))
        obs[self._n_rays + 2] = np.float32(np.clip(math.cos(heading_error), -1.0, 1.0))
        obs[self._n_rays + 3] = np.clip(proj.remaining / track.length, 0.0, 1.0)
        obs[self._n_rays + 4] = np.clip(proj.lateral / track.half_width, -1.0, 1.0)
        return obs

    def _make_info(
        self,
        reason: str,
        *,
        prev_remaining: float,
        success: bool | None = None,
        collision: bool | None = None,
    ) -> dict[str, Any]:
        """汇总 info；同时提供奖励函数所需的原始量（非归一化）。"""
        assert self._proj is not None
        state: CarState = self.car.state
        proj = self._proj
        heading_error = wrap_angle(state.psi - proj.tangent_angle)
        return {
            "step": int(self.steps),
            "track_id": self.track.name,
            "track_length": float(self.track.length),
            "terminal_reason": reason,
            "success": bool(reason == "goal") if success is None else bool(success),
            "collision": bool(reason == "crash") if collision is None else bool(collision),
            "speed": float(state.v),
            "lateral": float(proj.lateral),
            "s": float(proj.s),
            "d_remaining": float(proj.remaining),
            "prev_d_remaining": float(prev_remaining),
            "heading_error": float(heading_error),
            "max_lateral": float(self.max_lateral),
            "car_state": (float(state.x), float(state.y), float(state.psi), float(state.v)),
        }

    # ------------------------------------------------------------------
    # 渲染（Pygame 采用延迟导入，训练路径不依赖显示设备）
    # ------------------------------------------------------------------

    def _ensure_pygame(self):
        if self._pygame is not None:
            return self._pygame
        import pygame  # 延迟导入：仅在 render 时加载

        if self.render_mode == "human":
            if not pygame.display.get_init():
                pygame.display.init()
            self._screen = pygame.display.set_mode(self.render_size)
            pygame.display.set_caption(f"racetrack-rl [{self.track.name}]")
            self._clock = pygame.time.Clock()
        try:
            if not pygame.font.get_init():
                pygame.font.init()
            self._font = pygame.font.Font(None, 22)
        except Exception:  # 字体不可用时退化为无 HUD 渲染
            self._font = None
        self._pygame = pygame
        return pygame

    def _get_surface(self):
        if self._surface is None:
            self._surface = self._pygame.Surface(self.render_size)
        return self._surface

    def _ensure_view(self) -> tuple[float, float, float]:
        """计算世界坐标到屏幕坐标的等比缩放与偏移，结果缓存到 ``_view``。"""
        if self._view is not None:
            return self._view
        pts = np.concatenate(
            [self.track.centerline, self.track.left_boundary, self.track.right_boundary], axis=0
        )
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        margin_world = 4.0
        span = np.maximum(max_xy - min_xy, 1e-6) + 2.0 * margin_world
        width_px, height_px = self.render_size
        pad_px = 28.0
        scale = min((width_px - 2 * pad_px) / span[0], (height_px - 2 * pad_px) / span[1])
        # 世界 (x, y) -> 屏幕 (sx, sy)，屏幕 y 轴向下，因此对 y 取反
        left_world = min_xy[0] - margin_world
        top_world = max_xy[1] + margin_world
        offset_x_px = (width_px - span[0] * scale) / 2.0
        offset_y_px = (height_px - span[1] * scale) / 2.0

        def to_screen(x: float, y: float) -> tuple[float, float]:
            return (
                offset_x_px + (x - left_world) * scale,
                offset_y_px + (top_world - y) * scale,
            )

        self._to_screen = to_screen  # type: ignore[attr-defined]
        self._view = (scale, offset_x_px, offset_y_px)
        return self._view

    def _world_to_screen(self, x: float, y: float) -> tuple[float, float]:
        self._ensure_view()
        return self._to_screen(x, y)  # type: ignore[attr-defined]

    def _draw(self, surface, pygame) -> None:
        """在给定 Surface 上绘制当前帧。"""
        self._ensure_view()
        surface.fill(_BG_COLOR)

        def to_px(points: np.ndarray) -> list[tuple[float, float]]:
            return [self._world_to_screen(float(px), float(py)) for px, py in points]

        left_px = to_px(self.track.left_boundary)
        right_px = to_px(self.track.right_boundary)

        # 路面（左右边界围成的多边形）
        pygame.draw.polygon(surface, _ROAD_COLOR, left_px + right_px[::-1])
        # 左右边界线
        pygame.draw.lines(surface, _BORDER_COLOR, False, left_px, 2)
        pygame.draw.lines(surface, _BORDER_COLOR, False, right_px, 2)

        # 中心线虚线
        center_px = to_px(self.track.centerline)
        pattern = 6
        for i in range(0, len(center_px) - 1, pattern * 2):
            j = min(i + pattern, len(center_px) - 1)
            if j > i:
                pygame.draw.line(surface, _CENTER_COLOR, center_px[i], center_px[j], 1)

        # 起点线与终点线
        self._draw_cross_line(surface, pygame, 0, _START_COLOR, 4)
        self._draw_cross_line(surface, pygame, -1, _GOAL_COLOR, 5)

        state = self.car.state

        # 射线
        if self.show_rays and self._last_ray_distances is not None:
            ox, oy = self._world_to_screen(state.x, state.y)
            world_angles = state.psi + np.deg2rad(self.ray_angles_deg)
            for angle, dist in zip(world_angles, self._last_ray_distances):
                ex = state.x + float(dist) * math.cos(float(angle))
                ey = state.y + float(dist) * math.sin(float(angle))
                ex_px, ey_px = self._world_to_screen(ex, ey)
                pygame.draw.line(surface, _RAY_COLOR, (ox, oy), (ex_px, ey_px), 1)

        # 车：按航向旋转的三角形车身（前端长 0.7、后端长 0.5、半宽 0.35）
        forward = np.array([math.cos(state.psi), math.sin(state.psi)])
        left_n = np.array([-forward[1], forward[0]])
        pos = np.array([state.x, state.y])
        body_world = np.array(
            [
                pos + forward * 0.75,
                pos - forward * 0.50 + left_n * 0.38,
                pos - forward * 0.25,
                pos - forward * 0.50 - left_n * 0.38,
            ]
        )
        body_px = to_px(body_world)
        pygame.draw.polygon(surface, _CAR_COLOR, body_px)
        pygame.draw.polygon(surface, _CAR_OUTLINE, body_px, 1)
        # 车头方向指示
        front_px = self._world_to_screen(*(pos + forward * 1.1))
        pygame.draw.line(surface, _CAR_OUTLINE, self._world_to_screen(*pos), front_px, 2)

        # HUD 文本
        if self._font is not None:
            if self._proj is not None:
                status = (
                    f"track={self.track.name}  step={self.steps}  v={state.v:.2f}  "
                    f"d_remaining={self._proj.remaining:.1f}  lateral={self._proj.lateral:+.2f}"
                )
            else:
                status = f"track={self.track.name}  step={self.steps}"
            text_surface = self._font.render(status, True, _TEXT_COLOR)
            surface.blit(text_surface, (12, 10))
            if self._episode_over:
                reason = "GOAL" if self._proj and self._proj.remaining <= self.finish_threshold else "END"
                end_surface = self._font.render(
                    f"Episode over ({reason}) - call reset()", True, _GOAL_COLOR
                )
                surface.blit(end_surface, (12, 32))

    def _draw_cross_line(self, surface, pygame, index: int, color, width: int) -> None:
        """在中心线指定顶点处画一条横跨赛道的起/终点线。"""
        center = self.track.centerline[index]
        normal = self.track.normals[index]
        half = self.track.half_width
        a = center + normal * half
        b = center - normal * half
        pygame.draw.line(
            surface,
            color,
            self._world_to_screen(float(a[0]), float(a[1])),
            self._world_to_screen(float(b[0]), float(b[1])),
            width,
        )
