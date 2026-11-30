"""`PickCube-ProprioDistractors`: noisy grasp and cube-position sensors on PickCube-v1.1."""

import numpy as np
import pytest
import torch

import custom_maniskill_tasks  # noqa: F401  (registers the ids under test)
from custom_maniskill_tasks import make_env

TASK = "PickCube-ProprioDistractors"
GRASP = dict(grasp_sensor="proprio")


def _env(seed=0, **kwargs):
    env = make_env(TASK, obs_mode="state_dict", **kwargs)
    obs, info = env.reset(seed=seed)
    return env, obs, info


def _zero(env):
    return torch.zeros(env.action_space.shape)


def _grasp_rollout(env, info, steps=40):
    """A scripted grasp: over the cube, down, close, lift. Returns (is_grasped, sensor) per step."""
    u = env.unwrapped
    grasped, on = [bool(info["is_grasped"][0])], [bool(info["grasp_sensor_on"][0])]
    for t in range(steps):
        cube, tcp = u.cube.pose.p[0], u.agent.tcp_pose.p[0]
        target = cube.clone()
        if t < 10:
            target[2] += 0.06
        gripper = 1.0 if t < 18 else -1.0
        if t >= 24:
            target[2] = 0.2
        action = torch.cat([torch.clamp((target - tcp) * 15, -1, 1), torch.tensor([gripper])])
        _, _, _, _, info = env.step(action)
        grasped.append(bool(info["is_grasped"][0]))
        on.append(bool(info["grasp_sensor_on"][0]))
    return np.array(grasped), np.array(on)


# -- defaults ----------------------------------------------------------------------------------- #


def test_default_is_pick_cube_v1_1():
    """No sensor by default: no extra keys, same scene, same images."""
    cams = [{"name": "wrist", "preset": "wrist", "resolution": 128}]
    for seed in range(2):
        a = make_env(TASK, obs_mode="rgb", cameras=cams)
        b = make_env("PickCube-v1.1", obs_mode="rgb", cameras=cams)
        oa, _ = a.reset(seed=seed)
        ob, _ = b.reset(seed=seed)
        assert set(oa["extra"]) == set(ob["extra"])
        torch.testing.assert_close(oa["sensor_data"]["hand_camera"]["rgb"], ob["sensor_data"]["hand_camera"]["rgb"])
        ua, ub = a.unwrapped, b.unwrapped
        torch.testing.assert_close(ua.cube.pose.raw_pose, ub.cube.pose.raw_pose)
        torch.testing.assert_close(ua.goal_site.pose.p, ub.goal_site.pose.p)
        torch.testing.assert_close(ua.agent.robot.get_qpos(), ub.agent.robot.get_qpos())
        a.close(), b.close()


def test_sensors_leave_the_scene_alone():
    """Turning both sensors on changes no draw of the task's own."""
    a, _, _ = _env(7, grasp_sensor="proprio", cube_sensor_std=0.1)
    b, _, _ = _env(7)
    for _ in range(5):
        a.step(_zero(a)), b.step(_zero(b))
    torch.testing.assert_close(a.unwrapped.cube.pose.raw_pose, b.unwrapped.cube.pose.raw_pose)
    torch.testing.assert_close(a.unwrapped.agent.robot.get_qpos(), b.unwrapped.agent.robot.get_qpos())
    a.close(), b.close()


# -- grasp sensor ------------------------------------------------------------------------------- #


def test_grasp_sensor_follows_the_grasp_flag():
    """p = (1, 0): on exactly when grasped; inverted: exactly when not. The script does grasp."""
    env, _, info = _env(1, **GRASP, grasp_sensor_p_grasped=1.0, grasp_sensor_p_not_grasped=0.0)
    grasped, on = _grasp_rollout(env, info)
    assert grasped.sum() >= 5, grasped
    np.testing.assert_array_equal(on, grasped)
    env.close()
    env, _, info = _env(1, **GRASP, grasp_sensor_mode="inverted", grasp_sensor_p_grasped=1.0, grasp_sensor_p_not_grasped=0.0)
    grasped_i, on = _grasp_rollout(env, info)
    np.testing.assert_array_equal(grasped_i, grasped)  # the sensor does not touch the dynamics
    np.testing.assert_array_equal(on, ~grasped)
    env.close()


def test_grasp_sensor_independent_and_off():
    env, _, info = _env(1, **GRASP, grasp_sensor_mode="independent", grasp_sensor_p_independent=1.0)
    _, on = _grasp_rollout(env, info, steps=10)
    assert on.all()
    env.close()
    env, _, info = _env(1, **GRASP, grasp_sensor_mode="off", grasp_sensor_p_grasped=1.0, grasp_sensor_p_not_grasped=1.0)
    _, on = _grasp_rollout(env, info, steps=10)
    assert not on.any()
    env.close()


def test_grasp_sensor_is_a_proprio_key():
    env, obs, info = _env(4, **GRASP, grasp_sensor_mode="independent")
    assert obs["extra"]["grasp_sensor"].shape == (1, 1)
    assert not hasattr(env.unwrapped, "led_on")
    for _ in range(15):
        assert float(obs["extra"]["grasp_sensor"][0, 0]) == float(info["grasp_sensor_on"][0])
        obs, _, _, _, info = env.step(_zero(env))
    env.close()


def test_grasp_sensor_rates_and_reproducibility():
    seqs = []
    for _ in range(2):
        env, _, _ = _env(5, **GRASP, grasp_sensor_mode="independent", grasp_sensor_p_independent=0.3)
        on = []
        for _ in range(49):
            _, _, _, _, info = env.step(_zero(env))
            on.append(bool(info["grasp_sensor_on"][0]))
            # a second evaluate in the same step does not redraw
            assert bool(env.unwrapped.get_info()["grasp_sensor_on"][0]) == on[-1]
        seqs.append(on)
        env.close()
    assert seqs[0] == seqs[1]
    assert 5 <= sum(seqs[0]) <= 25, sum(seqs[0])


def test_lamp_rides_on_the_hand():
    """The lit or the dark lamp is always at the same spot in the hand's frame; the other is parked."""
    env, obs, _ = _env(2, grasp_sensor="lamp", grasp_sensor_mode="independent")
    assert "grasp_sensor" not in obs["extra"]
    u = env.unwrapped
    ref = None
    for _ in range(8):
        env.step(torch.tensor([0.5, -0.3, 0.2, 1.0]))
        shown, hidden = (u.led_on, u.led_off) if bool(u._grasp_on[0]) else (u.led_off, u.led_on)
        local = u._led_link.pose.inv() * shown.pose
        if ref is None:
            ref = local.p.clone()
        torch.testing.assert_close(local.p, ref, atol=1e-4, rtol=0)
        assert float(hidden.pose.p[0, 2]) < -1
    env.close()


# -- cube sensor -------------------------------------------------------------------------------- #


def _cube_rollout(env, obs, info, steps=49):
    """(reading, true cube position, info noise) per step, under random actions."""
    u = env.unwrapped
    rows = []
    torch.manual_seed(0)
    for t in range(steps + 1):
        rows.append((obs["extra"]["cube_sensor"][0].clone(), u.cube.pose.p[0].clone(), info["cube_sensor_noise"][0].clone()))
        if t < steps:
            obs, _, _, _, info = env.step(torch.rand(env.action_space.shape) * 2 - 1)
    return [torch.stack(c).numpy() for c in zip(*rows)]


def test_cube_sensor_is_cube_plus_fresh_noise():
    env, obs, info = _env(3, cube_sensor_std=0.1)
    assert obs["extra"]["cube_sensor"].shape == (1, 3)
    reading, cube, noise = _cube_rollout(env, obs, info)
    np.testing.assert_allclose(reading - cube, noise, atol=1e-5)
    env.close()
    # pooled over episodes: zero mean, the std asked for, and fresh each step (never repeated, no lag-1
    # correlation; one env, reset per episode, so this is cheap enough for 30 full episodes)
    env = make_env(TASK, obs_mode="state_dict", cube_sensor_std=0.1)
    eps = []
    for seed in range(30):
        _, info = env.reset(seed=seed)
        e = [info["cube_sensor_noise"][0].clone()]
        for _ in range(49):
            _, _, _, _, info = env.step(_zero(env))
            e.append(info["cube_sensor_noise"][0].clone())
        eps.append(torch.stack(e).numpy())
    env.close()
    eps = np.stack(eps)  # (30, 50, 3)
    flat = eps.reshape(-1, 3)
    assert np.abs(flat.mean(0)).max() < 0.01, flat.mean(0)
    assert np.all(np.abs(flat.std(0) - 0.1) < 0.005), flat.std(0)
    assert (np.abs(np.diff(eps, axis=1)).max(-1) > 0).all()
    lag1 = np.mean([np.corrcoef(e[:-1, k], e[1:, k])[0, 1] for e in eps for k in range(3)])
    assert abs(lag1) < 0.08, lag1


def test_cube_sensor_reproducible_and_drawn_once_per_step():
    runs = []
    for _ in range(2):
        env, obs, info = _env(11, cube_sensor_std=0.05)
        readings = [obs["extra"]["cube_sensor"][0].clone()]
        for _ in range(10):
            obs, _, _, _, info = env.step(_zero(env))
            readings.append(obs["extra"]["cube_sensor"][0].clone())
            torch.testing.assert_close(env.unwrapped.get_info()["cube_sensor"][0], readings[-1])
        runs.append(torch.stack(readings))
        env.close()
    torch.testing.assert_close(runs[0], runs[1])


def test_cube_sensor_offset_and_decoy():
    env, obs, info = _env(3, cube_sensor_std=0.1, cube_sensor_mode="offset")
    reading, cube, noise = _cube_rollout(env, obs, info, steps=10)
    np.testing.assert_allclose(reading - noise - cube, np.tile([0.1, 0.0, 0.0], (len(cube), 1)), atol=1e-5)
    env.close()
    env, obs, info = _env(3, cube_sensor_std=0.1, cube_sensor_mode="decoy")
    u = env.unwrapped
    reading, cube, noise = _cube_rollout(env, obs, info, steps=10)
    decoy = reading - noise
    np.testing.assert_allclose(decoy, np.tile(decoy[:1], (len(decoy), 1)), atol=1e-6)  # stays put
    assert np.all(np.abs(decoy[0, :2]) <= u.cube_spawn_half_size) and abs(decoy[0, 2] - u.cube_half_size) < 1e-6
    assert np.linalg.norm(decoy[0] - cube[0]) > 1e-3
    env.close()
    # decoy and measure share the noise draws, so the evaluations differ only in what is measured
    env, obs, info = _env(3, cube_sensor_std=0.1)
    np.testing.assert_allclose(_cube_rollout(env, obs, info, steps=10)[2], noise, atol=1e-6)
    env.close()


def test_both_sensors_together():
    env, obs, info = _env(2, grasp_sensor="proprio", cube_sensor_std=0.1)
    assert obs["extra"]["grasp_sensor"].shape == (1, 1) and obs["extra"]["cube_sensor"].shape == (1, 3)
    env.close()


@pytest.mark.parametrize(
    "bad",
    [
        dict(grasp_sensor="led"),
        dict(grasp_sensor_mode="blink"),
        dict(grasp_sensor_p_grasped=1.5),
        dict(grasp_sensor_p_not_grasped=True),
        dict(cube_sensor_std=-0.1),
        dict(cube_sensor_std=True),
        dict(cube_sensor_mode="shuffle"),
        dict(cube_sensor_offset=(0.1, 0.0)),
    ],
)
def test_bad_kwargs_raise(bad):
    with pytest.raises(ValueError):
        make_env(TASK, obs_mode="state_dict", **bad)
