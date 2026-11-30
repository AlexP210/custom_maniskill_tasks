"""`PickCube-ProprioDistractors`: PickCube-v1.1 with cheap, noisy, reward-relevant extra sensors.

Each sensor is a readout of something the reward depends on that adds little once the scene is seen,
for testing whether a KL-penalised encoder drops it. Both are off by default, which gives exactly
PickCube-v1.1 (scene, reward, success, 50-step horizon, the hidden goal reaching the agent only
through `goal_pos`, the same seed giving the same cube, goal and robot start).

**Grasp sensor** (`grasp_sensor`: None | "proprio" | "lamp"). Each step a binary reading is on,
independently, with probability `grasp_sensor_p_grasped` (default 0.9) when the force-based grasp
flag (`agent.is_grasping(cube)`, the reward's `is_grasped`) is set after that step, and
`grasp_sensor_p_not_grasped` (default 0.1) when it is not.

- `proprio`: `obs["extra"]["grasp_sensor"]`, float 0/1, shape (num_envs, 1). Nothing is drawn.
- `lamp`: a small lamp riding on the Panda's hand in a fixed spot of the wrist camera's view (it sits
  in the camera's frame, so it never leaves the image); no observation key. The lit and the dark lamp
  are two kinematic, collision-free actors at the same spot, one parked under the floor: the GPU
  renderer cannot change a material after the scene is built, but it does move actors.

`grasp_sensor_mode` decouples it for evaluation: `grasp` (default), `inverted` (the probabilities
swapped), `independent` (on w.p. `grasp_sensor_p_independent`, default their mean, whatever the
grasp state), `off` (never on).

**Cube sensor** (`cube_sensor_std`: None or metres). `obs["extra"]["cube_sensor"]`, shape
(num_envs, 3): the cube's world position plus fresh N(0, std^2) noise on each axis every step, in
the same world frame as `tcp_pose` and `goal_pos`. Fresh noise each step, not a per-episode offset,
so the noise is unpredictable from one step to the next and only the cube position in it is.

`cube_sensor_mode` decouples it for evaluation:

- `measure` (default): as above.
- `offset`: the position shifted by `cube_sensor_offset` (metres, default (0.1, 0, 0)), plus noise.
- `decoy`: a decoy position drawn once per episode from the task's own cube distribution (uniform
  over the spawn square, on the table), plus noise; it stays put whatever the real cube does.

`info` carries what the probes need: `grasp_sensor_on` (the reading, also with `lamp`), and
`cube_sensor` / `cube_sensor_noise` (the reading and its noise draw alone, reading minus whatever
it measured). All draws come from streams of their own per env, seeded from the episode seed, so they
shift none of the task's own draws, and each sensor is drawn once per env and step (`evaluate` can run
more than once in a step).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from custom_maniskill_tasks.cameras import PANDA_RIG
from custom_maniskill_tasks.tasks import CONTROL_MODE, PickCubeFullHorizonEnv

GRASP_SENSORS = (None, "proprio", "lamp")
GRASP_SENSOR_MODES = ("grasp", "inverted", "independent", "off")
CUBE_SENSOR_MODES = ("measure", "offset", "decoy")

LED_RADIUS = 0.006
"""Metres: about 25 px across in a 224 px wrist image."""
LED_CAMERA_OFFSET = (0.07, 0.04, 0.035)
"""Where the lamp sits in the wrist camera's frame (x along its view, y to the image's left, z to its
top), metres: up and to the left of the image centre, clear of the fingers and the cube under them."""
LED_ON_COLOUR = (1.0, 0.85, 0.1, 1.0)
LED_OFF_COLOUR = (0.08, 0.08, 0.08, 1.0)
PARKED = (0.0, 0.0, -5.0)
"""Where the unused lamp waits: under the floor, out of every camera."""
_GRASP_SALT = 0x11647ED
_CUBE_SALT = 0x0C0BE5E7


def _probability(name, p):
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be a probability in [0, 1], got {p!r}")
    return float(p)


@register_env("PickCube-ProprioDistractors", max_episode_steps=50, control_mode=CONTROL_MODE)
class PickCubeProprioDistractorsEnv(PickCubeFullHorizonEnv):
    """PickCube-v1.1 with optional noisy grasp and cube-position sensors (see `proprio_distractors`)."""

    def __init__(
        self,
        *args,
        grasp_sensor: str | None = None,
        grasp_sensor_mode: str = "grasp",
        grasp_sensor_p_grasped: float = 0.9,
        grasp_sensor_p_not_grasped: float = 0.1,
        grasp_sensor_p_independent: float | None = None,
        cube_sensor_std: float | None = None,
        cube_sensor_mode: str = "measure",
        cube_sensor_offset: Sequence[float] = (0.1, 0.0, 0.0),
        **kwargs,
    ):
        if grasp_sensor not in GRASP_SENSORS:
            raise ValueError(f"grasp_sensor {grasp_sensor!r} is not one of {GRASP_SENSORS}")
        if grasp_sensor_mode not in GRASP_SENSOR_MODES:
            raise ValueError(f"grasp_sensor_mode {grasp_sensor_mode!r} is not one of {GRASP_SENSOR_MODES}")
        if cube_sensor_mode not in CUBE_SENSOR_MODES:
            raise ValueError(f"cube_sensor_mode {cube_sensor_mode!r} is not one of {CUBE_SENSOR_MODES}")
        if cube_sensor_std is not None and (
            isinstance(cube_sensor_std, bool) or not isinstance(cube_sensor_std, (int, float)) or cube_sensor_std < 0
        ):
            raise ValueError(f"cube_sensor_std must be None or a non-negative number of metres, got {cube_sensor_std!r}")
        offset = np.asarray(cube_sensor_offset, dtype=np.float64)
        if offset.shape != (3,):
            raise ValueError(f"cube_sensor_offset must be 3 numbers (metres), got {cube_sensor_offset!r}")
        self.grasp_sensor = grasp_sensor
        self.grasp_sensor_mode = grasp_sensor_mode
        self.grasp_sensor_p_grasped = _probability("grasp_sensor_p_grasped", grasp_sensor_p_grasped)
        self.grasp_sensor_p_not_grasped = _probability("grasp_sensor_p_not_grasped", grasp_sensor_p_not_grasped)
        if grasp_sensor_p_independent is None:
            grasp_sensor_p_independent = 0.5 * (self.grasp_sensor_p_grasped + self.grasp_sensor_p_not_grasped)
        self.grasp_sensor_p_independent = _probability("grasp_sensor_p_independent", grasp_sensor_p_independent)
        self.cube_sensor_std = None if cube_sensor_std is None else float(cube_sensor_std)
        self.cube_sensor_mode = cube_sensor_mode
        self.cube_sensor_offset = offset
        self._main_rng = np.random.RandomState(_GRASP_SALT ^ _CUBE_SALT)
        self._reseed = False
        super().__init__(*args, **kwargs)

    # -- scene ---------------------------------------------------------------------------------- #

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        n = self.num_envs
        if self.grasp_sensor == "lamp":
            self.led_on = self._build_lamp("led_on", LED_ON_COLOUR, emission=LED_ON_COLOUR)
            self.led_off = self._build_lamp("led_off", LED_OFF_COLOUR, emission=None)
            self._led_local = Pose.create(PANDA_RIG.local_pose * sapien.Pose(p=list(LED_CAMERA_OFFSET)), device=self.device)
            self._led_link = self.agent.robot.links_map[PANDA_RIG.mount_link]
        self._drawn_at = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self._grasp_on = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._cube_noise = torch.zeros(n, 3, device=self.device)
        self._decoy = torch.zeros(n, 3, device=self.device)
        self._grasp_rngs = [np.random.RandomState(_GRASP_SALT + i) for i in range(n)]
        self._cube_rngs = [np.random.RandomState(_CUBE_SALT + i) for i in range(n)]

    def _build_lamp(self, name, colour, emission):
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(
            base_color=list(colour),
            emission=[0.0, 0.0, 0.0, 1.0] if emission is None else [2.0 * c for c in emission[:3]] + [1.0],
            roughness=0.6,
            metallic=0.0,
        )
        builder.add_sphere_visual(radius=LED_RADIUS, material=material)
        builder.initial_pose = sapien.Pose(p=list(PARKED))
        return builder.build_kinematic(name=name)

    # -- episode -------------------------------------------------------------------------------- #

    def reset(self, seed=None, options=None):
        self._reseed = seed is not None
        return super().reset(seed=seed, options=options)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        decoys = []
        for i in env_idx.cpu().tolist():
            # each env's own streams, from its episode seed when this reset was seeded
            seed = int(self._episode_seed[i]) if self._reseed else int(self._main_rng.randint(2**31))
            self._grasp_rngs[i] = np.random.RandomState((seed ^ _GRASP_SALT) % 2**32)
            self._cube_rngs[i] = np.random.RandomState((seed ^ _CUBE_SALT) % 2**32)
            # drawn whatever the mode, so `decoy` and `measure` share their noise draws
            xy = self._cube_rngs[i].uniform(-self.cube_spawn_half_size, self.cube_spawn_half_size, size=2)
            decoys.append([xy[0] + self.cube_spawn_center[0], xy[1] + self.cube_spawn_center[1], self.cube_half_size])
        self._decoy[env_idx] = torch.as_tensor(decoys, dtype=torch.float32, device=self.device)
        self._drawn_at[env_idx] = -1

    def evaluate(self):
        info = super().evaluate()
        self._draw_sensors(info["is_grasped"])
        if self.grasp_sensor is not None:
            info["grasp_sensor_on"] = self._grasp_on.clone()
        if self.cube_sensor_std is not None:
            info["cube_sensor"] = self._cube_target() + self._cube_noise
            info["cube_sensor_noise"] = self._cube_noise.clone()
        return info

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.grasp_sensor == "proprio":
            obs["grasp_sensor"] = info["grasp_sensor_on"].float()[:, None]
        if self.cube_sensor_std is not None:
            obs["cube_sensor"] = info["cube_sensor"]
        return obs

    # -- sensors -------------------------------------------------------------------------------- #

    def _cube_target(self) -> torch.Tensor:
        """What the cube sensor measures this step, before its noise."""
        if self.cube_sensor_mode == "decoy":
            return self._decoy
        p = self.cube.pose.p
        if self.cube_sensor_mode == "offset":
            p = p + torch.as_tensor(self.cube_sensor_offset, dtype=p.dtype, device=p.device)
        return p

    def _grasp_probability(self, grasped: torch.Tensor) -> torch.Tensor:
        hi = torch.full(grasped.shape, self.grasp_sensor_p_grasped, device=self.device)
        lo = torch.full(grasped.shape, self.grasp_sensor_p_not_grasped, device=self.device)
        if self.grasp_sensor_mode == "grasp":
            return torch.where(grasped, hi, lo)
        if self.grasp_sensor_mode == "inverted":
            return torch.where(grasped, lo, hi)
        if self.grasp_sensor_mode == "independent":
            return torch.full_like(hi, self.grasp_sensor_p_independent)
        return torch.zeros_like(hi)  # off

    def _draw_sensors(self, grasped: torch.Tensor) -> None:
        """Draw each sensor once per env and step, then place the lamp.

        `evaluate` runs after the step's physics and before its observation is captured, in `step`
        and in `reset` alike, so this step's observation carries this step's readings.
        """
        steps = self.elapsed_steps.to(self.device).long().reshape(-1).expand(self.num_envs)
        fresh = (self._drawn_at != steps).nonzero().reshape(-1)
        if len(fresh):
            idx = fresh.cpu().tolist()
            if self.grasp_sensor is not None:
                u = torch.as_tensor([self._grasp_rngs[i].random_sample() for i in idx], dtype=torch.float32, device=self.device)
                self._grasp_on[fresh] = u < self._grasp_probability(grasped.to(self.device).reshape(-1)[fresh])
            if self.cube_sensor_std is not None:
                eps = np.stack([self._cube_rngs[i].standard_normal(3) for i in idx]) * self.cube_sensor_std
                self._cube_noise[fresh] = torch.as_tensor(eps, dtype=torch.float32, device=self.device)
            self._drawn_at[fresh] = steps[fresh]
        if self.grasp_sensor == "lamp":
            self._place_lamps()

    def _place_lamps(self) -> None:
        at = self._led_link.pose * self._led_local
        parked = torch.as_tensor(PARKED, dtype=torch.float32, device=self.device).expand(self.num_envs, 3)
        on = self._grasp_on[:, None]
        self.led_on.set_pose(Pose.create_from_pq(torch.where(on, at.p, parked), at.q))
        self.led_off.set_pose(Pose.create_from_pq(torch.where(on, parked, at.p), at.q))
        if self.scene.gpu_sim_enabled:
            # BaseEnv.step never applies rigid-body data (only reset does); every other body's row
            # holds the state fetched after the last step, so it is written back unchanged
            self.scene.px.gpu_apply_rigid_dynamic_data()
            self.scene.px.gpu_fetch_rigid_dynamic_data()
