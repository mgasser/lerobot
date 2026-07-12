#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Waveshare RaspRover mobile base + RoArm-M3-S arm as a single LeRobot robot.

Follows the LeKiwi convention of one flat action/observation dict mixing arm
joint positions (``arm_*.pos``, degrees) with base body velocities (``x.vel``
in m/s, ``theta.vel`` in deg/s) plus the camera pan-tilt head (``pan.pos`` /
``tilt.pos``, degrees), and the EarthRover pattern of talking JSON to a
controller board instead of a motors bus.

The rover T-codes follow the Waveshare UGV sub-controller command set
(wiki "08 Sub-controller JSON Command Set" / `json_cmd.h` in
waveshareteam/ugv_rpi) — verify against your firmware during bring-up.
"""

import json
import logging
import math
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_waveshare_rover_arm import WaveshareRoverArmConfig

logger = logging.getLogger(__name__)

ARM_JOINTS = ("base", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper")

# Rover sub-controller T-codes (verify on hardware, see module docstring).
T_ROS_CTRL = 13  # {"T":13,"X":<linear m/s>,"Z":<angular rad/s>}
T_GIMBAL_CTRL = 133  # {"T":133,"X":<pan deg>,"Y":<tilt deg>,"SPD":0,"ACC":0}


class WaveshareRoverArm(Robot):
    """RaspRover + RoArm-M3-S (+ pan-tilt camera head) as one robot.

    Requires the optional packages ``pyserial`` and ``roarm-sdk``.
    """

    config_class = WaveshareRoverArmConfig
    name = "waveshare_rover_arm"

    def __init__(self, config: WaveshareRoverArmConfig):
        super().__init__(config)
        self.config = config
        self.cameras = make_cameras_from_configs(config.cameras)
        self._arm: Any = None
        self._base_serial: Any = None
        # The rover firmware does not echo commanded body velocity or gimbal
        # angles back in a documented way yet, so observations mirror the last
        # command (TODO: parse T-code feedback frames during bring-up).
        self._last_base_vel = {"x.vel": 0.0, "theta.vel": 0.0}
        self._last_pan_tilt = {"pan.pos": 0.0, "tilt.pos": 0.0}

    @property
    def _state_ft(self) -> dict[str, type]:
        return dict.fromkeys(
            (
                *(f"arm_{joint}.pos" for joint in ARM_JOINTS),
                "x.vel",
                "theta.vel",
                "pan.pos",
                "tilt.pos",
            ),
            float,
        )

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._state_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._state_ft

    @property
    def is_connected(self) -> bool:
        return (
            self._arm is not None
            and self._base_serial is not None
            and all(cam.is_connected for cam in self.cameras.values())
        )

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        import serial  # optional dependency, guarded
        from roarm_sdk.roarm import roarm  # optional dependency, guarded

        self._base_serial = serial.Serial(self.config.base_port, self.config.base_baud, timeout=0.2)
        self._arm = roarm(roarm_type="roarm_m3", port=self.config.arm_port, baudrate=self.config.arm_baud)
        for cam in self.cameras.values():
            cam.connect()
        self.configure()
        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        # Both ESP32 controllers handle servo calibration internally.
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        self._arm.torque_set(1)
        self.stop_base()

    def _send_base_cmd(self, payload: dict) -> None:
        self._base_serial.write((json.dumps(payload) + "\n").encode("utf-8"))

    def _get_arm_pos(self) -> dict[str, float]:
        angles = self._arm.joints_angle_get()
        return {f"arm_{joint}.pos": float(pos) for joint, pos in zip(ARM_JOINTS, angles, strict=True)}

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs_dict: RobotObservation = {
            **self._get_arm_pos(),
            **self._last_base_vel,
            **self._last_pan_tilt,
        }
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.async_read()
        return obs_dict

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        arm_goal = {k: v for k, v in action.items() if k.startswith("arm_") and k.endswith(".pos")}

        if arm_goal and self.config.max_relative_target is not None:
            present = self._get_arm_pos()
            goal_present = {k: (v, present[k]) for k, v in arm_goal.items()}
            max_relative = self.config.max_relative_target
            if isinstance(max_relative, dict):
                max_relative = {
                    f"arm_{k}.pos": v for k, v in max_relative.items() if f"arm_{k}.pos" in goal_present
                }
            arm_goal = ensure_safe_goal_position(goal_present, max_relative)

        if arm_goal:
            # roarm-sdk drives all six joints at once; fill unspecified joints
            # with their present position.
            current = self._get_arm_pos()
            merged = {**current, **arm_goal}
            angles = [merged[f"arm_{joint}.pos"] for joint in ARM_JOINTS]
            self._arm.joints_angle_ctrl(angles=angles, speed=self.config.arm_speed, acc=self.config.arm_acc)

        base_sent: dict[str, float] = {}
        if "x.vel" in action or "theta.vel" in action:
            x_vel = float(action.get("x.vel", 0.0))
            theta_vel = float(action.get("theta.vel", 0.0))
            x_vel = max(-self.config.max_linear_speed_mps, min(x_vel, self.config.max_linear_speed_mps))
            theta_vel = max(
                -self.config.max_angular_speed_dps, min(theta_vel, self.config.max_angular_speed_dps)
            )
            self._send_base_cmd(
                {"T": T_ROS_CTRL, "X": round(x_vel, 3), "Z": round(math.radians(theta_vel), 3)}
            )
            base_sent = {"x.vel": x_vel, "theta.vel": theta_vel}
            self._last_base_vel = dict(base_sent)

        pan_tilt_sent: dict[str, float] = {}
        if "pan.pos" in action or "tilt.pos" in action:
            pan = float(action.get("pan.pos", self._last_pan_tilt["pan.pos"]))
            tilt = float(action.get("tilt.pos", self._last_pan_tilt["tilt.pos"]))
            self._send_base_cmd(
                {"T": T_GIMBAL_CTRL, "X": round(pan, 1), "Y": round(tilt, 1), "SPD": 0, "ACC": 0}
            )
            pan_tilt_sent = {"pan.pos": pan, "tilt.pos": tilt}
            self._last_pan_tilt = dict(pan_tilt_sent)

        return {**arm_goal, **base_sent, **pan_tilt_sent}

    def stop_base(self) -> None:
        self._send_base_cmd({"T": T_ROS_CTRL, "X": 0, "Z": 0})
        self._last_base_vel = {"x.vel": 0.0, "theta.vel": 0.0}

    @check_if_not_connected
    def disconnect(self) -> None:
        try:
            self.stop_base()
            if self.config.disable_torque_on_disconnect:
                self._arm.torque_set(0)
        finally:
            self._base_serial.close()
            self._base_serial = None
            if hasattr(self._arm, "disconnect"):  # not present in every roarm-sdk release
                self._arm.disconnect()
            self._arm = None
            for cam in self.cameras.values():
                cam.disconnect()
        logger.info(f"{self} disconnected.")
