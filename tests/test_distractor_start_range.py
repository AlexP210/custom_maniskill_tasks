"""`distractor_start_range`: script start steps drawn from (lo, hi), negative ones pre-rolled at reset."""

import numpy as np
import pytest
import torch

import custom_maniskill_tasks  # noqa: F401  (registers the ids under test)
from custom_maniskill_tasks import make_env
from custom_maniskill_tasks.distractor_robots import REST_QPOS

TASK = "PickCube-MultiArmDistractors-ShuffledPositions"


def _env(seed, **kwargs):
    env = make_env(TASK, obs_mode="state_dict", **kwargs)
    obs, _ = env.reset(seed=seed)
    return env, obs


def _zero(env):
    return torch.zeros(env.action_space.shape)


def _dqpos(u):
    return torch.stack([u.distractors[n].robot.get_qpos()[0] for n in u.distractor_names])


def test_range_changes_only_the_timing():
    """Default: starts 0..max. Any range: the same scene (distractor cubes, goals, alignment) as the default."""
    for seed in range(4):
        a, _ = _env(seed)
        hi = a.unwrapped.distractor_max_start_delay
        b, _ = _env(seed, distractor_start_range=(0, hi))
        ua, ub = a.unwrapped, b.unwrapped
        assert 0 <= int(ua._distractor_delay.min()) and int(ua._distractor_delay.max()) <= hi
        assert 0 <= int(ub._distractor_delay.min()) and int(ub._distractor_delay.max()) <= hi
        torch.testing.assert_close(ua._distractor_goal, ub._distractor_goal)
        torch.testing.assert_close(ua._distractor_aligned, ub._distractor_aligned)
        for n in ua.distractor_names:
            torch.testing.assert_close(ua.distractor_cubes[n].pose.raw_pose, ub.distractor_cubes[n].pose.raw_pose)
        a.close(), b.close()


def test_draws_cover_the_range_and_leave_the_rest_of_the_scene():
    starts = []
    for seed in range(20):
        r, _ = _env(seed, distractor_start_range=(-50, 50))
        d, _ = _env(seed)
        ur, ud = r.unwrapped, d.unwrapped
        starts += ur._distractor_delay[:, 0].tolist()
        # the task's own draws and the agent's state are untouched by the pre-roll
        for actor in ("cube", "goal_site"):
            torch.testing.assert_close(getattr(ur, actor).pose.raw_pose, getattr(ud, actor).pose.raw_pose)
        torch.testing.assert_close(ur.agent.robot.get_qpos(), ud.agent.robot.get_qpos())
        torch.testing.assert_close(ur._distractor_goal, ud._distractor_goal)
        r.close(), d.close()
    starts = np.array(starts)
    assert starts.min() >= -50 and starts.max() <= 50
    assert (starts < -20).any() and (starts > 20).any(), starts


def test_negative_start_opens_mid_trajectory():
    """A start of -s at reset is where a start of 0 is after s steps (the scripts don't depend on the agent)."""
    for s in (5, 12, 30):
        pre, obs = _env(3, distractor_start_range=(-s, -s))
        ref, _ = _env(3, distractor_start_range=(0, 0))
        for _ in range(s):
            ref.step(_zero(ref))
        up, ur = pre.unwrapped, ref.unwrapped
        torch.testing.assert_close(_dqpos(up), _dqpos(ur), atol=2e-3, rtol=0)
        for n in up.distractor_names:
            torch.testing.assert_close(up.distractor_cubes[n].pose.p, ur.distractor_cubes[n].pose.p, atol=2e-3, rtol=0)
        assert (_dqpos(up)[:, :7] - torch.as_tensor(REST_QPOS[:7], dtype=torch.float32)).abs().max() > 0.05
        # and the episode carries on from there: the clocks stay s apart
        for _ in range(10):
            pre.step(_zero(pre)), ref.step(_zero(ref))
        torch.testing.assert_close(_dqpos(up), _dqpos(ur), atol=5e-3, rtol=0)
        assert int(up.elapsed_steps[0]) == 10
        pre.close(), ref.close()


def test_first_observation_shows_the_preroll():
    """reset's observation is rendered after the pre-roll, not before it."""
    env = make_env(TASK, obs_mode="rgb", distractor_start_range=(-30, -30))
    obs, _ = env.reset(seed=3)
    again = env.unwrapped.get_obs(env.unwrapped.get_info())
    for cam, data in obs["sensor_data"].items():
        torch.testing.assert_close(data["rgb"], again["sensor_data"][cam]["rgb"])
    still = make_env(TASK, obs_mode="rgb", distractor_start_range=(0, 0))
    obs0, _ = still.reset(seed=3)
    cam = next(iter(obs["sensor_data"]))
    assert (obs["sensor_data"][cam]["rgb"].float() - obs0["sensor_data"][cam]["rgb"].float()).abs().mean() > 0.1
    env.close(), still.close()


def test_still_overrides_the_range():
    env, _ = _env(3, distractor_start_range=(-30, -30), distractors_still=True)
    u = env.unwrapped
    torch.testing.assert_close(_dqpos(u), torch.as_tensor(REST_QPOS, dtype=torch.float32).expand(len(u.distractor_names), -1),
                               atol=1e-4, rtol=0)
    env.close()


@pytest.mark.parametrize("bad", [(5, -5), (0.5, 3), (True, 3)])
def test_bad_range_raises(bad):
    with pytest.raises(ValueError):
        make_env(TASK, obs_mode="state_dict", distractor_start_range=bad)
