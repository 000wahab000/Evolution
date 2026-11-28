"""Generic MuJoCo env: any MJCF with one free joint, 1-DoF joints and actuators.

Same contract as ``mujoco_env.MujocoDogEnv`` so the repo's GA can drive it
unchanged:

    reset() -> observation
    step(a)  -> (observation, reward, done, fallen)

What is different from the dog env, and why:

* Joints/actuators are discovered from the model, not hard-coded, so a 12-DoF
  biped (Berkeley Humanoid) or a 12-DoF quadruped (Spot) both work.
* ``<position>`` actuators take a target *angle*, not a torque.  The action is
  mapped to ``home_ctrl + a * action_scale * half_range`` and clipped to
  ``ctrlrange``.  ``<motor>`` models still get a torque command.
* Reset uses the model's ``home`` keyframe when there is one.
* Reward is velocity/upright/alive based, not the dog's absolute-position
  integral, and the episode ends when the torso tips over.

Observation (2 * n_joints + 10):
    n_joints  joint angles
    n_joints  joint velocities
    1         torso height
    4         torso quaternion (w, x, y, z)
    3         torso angular velocity
    2         torso linear velocity x, y
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import mujoco

ONE_DOF = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))

# MuJoCo models are read-only after compilation, so one compiled model can back
# many MjData instances.  The GA builds a fresh env per genome; without this
# cache it would re-parse every STL/OBJ on every rollout.
_MODEL_CACHE: dict[str, "mujoco.MjModel"] = {}


def _load_model(path: str) -> "mujoco.MjModel":
    model = _MODEL_CACHE.get(path)
    if model is None:
        model = mujoco.MjModel.from_xml_path(path)
        _MODEL_CACHE[path] = model
    return model


class GenericMujocoEnv:
    def __init__(
        self,
        xml_path,
        max_steps=1000,
        action_scale=0.5,
        ctrl_mode="auto",
        fall_up=0.5,
        fall_height=None,
        w_forward=2.0,
        w_up=1.0,
        w_alive=0.5,
        w_lateral=0.5,
        w_energy=0.001,
    ):
        self.xml_path = str(Path(xml_path).resolve())
        self.model = _load_model(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.fall_up = float(fall_up)
        self.w_forward = float(w_forward)
        self.w_up = float(w_up)
        self.w_alive = float(w_alive)
        self.w_lateral = float(w_lateral)
        self.w_energy = float(w_energy)

        # --- joints -------------------------------------------------------
        self.free_qpos = -1
        self.free_dof = -1
        self.torso_id = 0
        self.joints = []  # [(qpos adr, dof adr)]
        self.joint_names = []
        for j in range(self.model.njnt):
            jtype = int(self.model.jnt_type[j])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE) and self.free_qpos < 0:
                self.free_qpos = int(self.model.jnt_qposadr[j])
                self.free_dof = int(self.model.jnt_dofadr[j])
                self.torso_id = int(self.model.jnt_bodyid[j])
            elif jtype in ONE_DOF:
                self.joints.append(
                    (int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j]))
                )
                self.joint_names.append(mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j))
        if self.free_qpos < 0:
            raise ValueError(f"{self.xml_path} needs a free joint on the torso")

        self.obs_size = 2 * len(self.joints) + 1 + 4 + 3 + 2
        self.act_size = int(self.model.nu)
        if self.act_size == 0:
            raise ValueError(f"{self.xml_path} has no actuators")

        # --- actuators ----------------------------------------------------
        is_position = [
            int(self.model.actuator_biastype[i]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            for i in range(self.act_size)
        ]
        if ctrl_mode == "auto":
            self.ctrl_mode = "position" if all(is_position) else "torque"
        else:
            self.ctrl_mode = ctrl_mode

        self.ctrl_limited = np.asarray(self.model.actuator_ctrllimited, dtype=bool)
        lo = np.asarray(self.model.actuator_ctrlrange[:, 0], dtype=np.float64)
        hi = np.asarray(self.model.actuator_ctrlrange[:, 1], dtype=np.float64)
        self.ctrl_lo, self.ctrl_hi = lo, hi
        # position: how far from home one unit of action reaches
        self.half_span = np.where(self.ctrl_limited, 0.5 * (hi - lo), 1.0)
        # torque: one unit of action is the full ctrlrange (e.g. the dog's +/-1)
        self.torque_scale = np.where(self.ctrl_limited, np.maximum(np.abs(lo), np.abs(hi)), 1.0)

        self.nominal_ctrl = np.zeros(self.act_size, dtype=np.float64)
        if self.model.nkey > 0:
            self.nominal_ctrl[:] = self.model.key_ctrl[0]
        elif self.ctrl_limited.any():
            self.nominal_ctrl[:] = np.where(self.ctrl_limited, 0.5 * (lo + hi), 0.0)

        # --- fall threshold ----------------------------------------------
        home_height = float(self.model.qpos0[self.free_qpos + 2])
        if self.model.nkey > 0:
            home_height = float(self.model.key_qpos[0][self.free_qpos + 2])
        self.home_height = home_height
        self.fall_height = 0.6 * home_height if fall_height is None else float(fall_height)

        self.steps = 0
        self.start_x = 0.0

    # ------------------------------------------------------------------ obs
    def _observation(self):
        d = self.data
        values = [d.qpos[q] for q, _ in self.joints]
        values += [d.qvel[v] for _, v in self.joints]
        values.append(d.qpos[self.free_qpos + 2])          # torso height
        values.extend(d.qpos[self.free_qpos + 3:self.free_qpos + 7])   # quaternion
        values.extend(d.qvel[self.free_dof + 3:self.free_dof + 6])     # angular vel
        values.extend(d.qvel[self.free_dof:self.free_dof + 2])         # linear vel
        return np.asarray(values, dtype=np.float32)

    # ---------------------------------------------------------------- reset
    def reset(self, pose_noise=None):
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)

        if pose_noise:
            for q, _ in self.joints:
                self.data.qpos[q] += np.random.normal(0.0, pose_noise)
            for _, v in self.joints:
                self.data.qvel[v] += np.random.normal(0.0, pose_noise)

        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.start_x = float(self.data.qpos[self.free_qpos])
        return self._observation()

    # ----------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        if self.ctrl_mode == "position":
            ctrl = self.nominal_ctrl + a * self.action_scale * self.half_span
        else:
            ctrl = a * self.torque_scale
        self.data.ctrl[:] = np.where(self.ctrl_limited, np.clip(ctrl, self.ctrl_lo, self.ctrl_hi), ctrl)

        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        d = self.data
        vx = float(d.qvel[self.free_dof])
        vy = float(d.qvel[self.free_dof + 1])
        up = float(d.xmat[self.torso_id][8])  # world z-component of torso z-axis
        height = float(d.qpos[self.free_qpos + 2])

        reward = (
            self.w_forward * max(vx, 0.0)
            + self.w_up * up
            + self.w_alive
            - self.w_lateral * abs(vy)
            - self.w_energy * float(np.sum(a * a))
        )

        fallen = bool(up < self.fall_up or height < self.fall_height)
        done = bool(fallen or self.steps >= self.max_steps)
        return self._observation(), reward, done, fallen

    # -------------------------------------------------------------- helpers
    def summary(self):
        return {
            "model": Path(self.xml_path).name,
            "obs": self.obs_size,
            "act": self.act_size,
            "joints": len(self.joints),
            "ctrl_mode": self.ctrl_mode,
            "home_height": round(self.home_height, 3),
            "fall_height": round(self.fall_height, 3),
        }
