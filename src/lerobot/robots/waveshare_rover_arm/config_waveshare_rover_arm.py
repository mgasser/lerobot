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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("waveshare_rover_arm")
@dataclass
class WaveshareRoverArmConfig(RobotConfig):
    """Waveshare RaspRover (UGV base + 2-DOF pan-tilt) with a RoArm-M3-S arm.

    Both sub-controllers are ESP32 boards speaking JSON: the rover over the
    Raspberry Pi's GPIO UART, the arm over USB serial via the `roarm-sdk`
    package (`pip install roarm-sdk pyserial`).
    """

    # RoArm-M3-S over USB serial (roarm-sdk)
    arm_port: str = "/dev/ttyUSB0"
    arm_baud: int = 115200
    # Rover ESP32 sub-controller over GPIO UART
    base_port: str = "/dev/ttyAMA0"
    base_baud: int = 115200

    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # Caps the per-step arm joint delta (degrees); scalar for all joints or a
    # per-joint dict. None disables the clamp.
    max_relative_target: float | dict[str, float] | None = 5.0

    # Base velocity ceilings applied in send_action.
    max_linear_speed_mps: float = 0.4
    max_angular_speed_dps: float = 120.0

    # Arm speed passed to roarm-sdk joint commands (servo-speed units).
    arm_speed: int = 25
    arm_acc: int = 10

    disable_torque_on_disconnect: bool = True
