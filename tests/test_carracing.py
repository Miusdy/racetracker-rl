"""Tests for the optional CarRacing adapter and CNN Q-network (P2)."""
import numpy as np
import pytest
import torch

from racetrack_rl.envs.carracing_adapter import detect_carracing_id, resize_frame
from racetrack_rl.models.cnn_q import CNNQNetwork


def test_resize_frame_shape_and_dtype():
    frame = np.random.randint(0, 255, size=(96, 96, 3), dtype=np.uint8)
    resized = resize_frame(frame, 84)
    assert resized.shape == (84, 84, 3)
    assert resized.dtype == np.uint8


def test_cnn_q_network_forward():
    net = CNNQNetwork(n_actions=5)
    obs = torch.randint(0, 255, (2, 84, 84, 3), dtype=torch.uint8)
    out = net(obs)
    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()


def test_carracing_adapter_when_box2d_available():
    pytest.importorskip("Box2D")
    if detect_carracing_id() is None:
        pytest.skip("CarRacing environment id not registered")
    from racetrack_rl.envs.carracing_adapter import make_carracing

    env = make_carracing(render_mode=None, image_size=84, discrete=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (84, 84, 3)
    assert obs.dtype == np.uint8
    obs, reward, terminated, truncated, info = env.step(1)
    assert obs.shape == (84, 84, 3)
    assert isinstance(reward, float)
    env.close()
