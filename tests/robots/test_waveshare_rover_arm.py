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

import json
import math
import sys
import types

import pytest

from lerobot.robots.waveshare_rover_arm import WaveshareRoverArm, WaveshareRoverArmConfig
from lerobot.robots.waveshare_rover_arm.waveshare_rover_arm import ARM_JOINTS, T_GIMBAL_CTRL, T_ROS_CTRL


class FakeSerial:
    """Captures JSON lines written to the rover ESP32."""

    instances: list["FakeSerial"] = []

    def __init__(self, port, baud, timeout=None):
        self.port = port
        self.baud = baud
        self.lines: list[dict] = []
        self.closed = False
        FakeSerial.instances.append(self)

    def write(self, data: bytes) -> None:
        self.lines.append(json.loads(data.decode("utf-8")))

    def close(self) -> None:
        self.closed = True


class FakeRoArm:
    """Mimics the roarm-sdk surface the robot uses."""

    instances: list["FakeRoArm"] = []

    def __init__(self, roarm_type, port, baudrate):
        self.roarm_type = roarm_type
        self.port = port
        self.baudrate = baudrate
        self.angles = [0.0] * len(ARM_JOINTS)
        self.torque = None
        self.commands: list[dict] = []
        FakeRoArm.instances.append(self)

    def joints_angle_get(self):
        return list(self.angles)

    def joints_angle_ctrl(self, angles, speed, acc):
        self.commands.append({"angles": list(angles), "speed": speed, "acc": acc})
        self.angles = list(angles)

    def torque_set(self, value):
        self.torque = value

    def disconnect(self):
        pass


@pytest.fixture
def fake_hardware(monkeypatch):
    FakeSerial.instances = []
    FakeRoArm.instances = []

    serial_module = types.ModuleType("serial")
    serial_module.Serial = FakeSerial
    monkeypatch.setitem(sys.modules, "serial", serial_module)

    roarm_pkg = types.ModuleType("roarm_sdk")
    roarm_module = types.ModuleType("roarm_sdk.roarm")
    roarm_module.roarm = FakeRoArm
    roarm_pkg.roarm = roarm_module
    monkeypatch.setitem(sys.modules, "roarm_sdk", roarm_pkg)
    monkeypatch.setitem(sys.modules, "roarm_sdk.roarm", roarm_module)


@pytest.fixture
def robot(fake_hardware) -> WaveshareRoverArm:
    robot = WaveshareRoverArm(WaveshareRoverArmConfig(id="test", cameras={}))
    robot.connect()
    yield robot
    if robot.is_connected:
        robot.disconnect()


def test_features_are_symmetric_and_typed(fake_hardware):
    robot = WaveshareRoverArm(WaveshareRoverArmConfig(id="test", cameras={}))
    expected_keys = {f"arm_{joint}.pos" for joint in ARM_JOINTS} | {
        "x.vel",
        "theta.vel",
        "pan.pos",
        "tilt.pos",
    }
    assert set(robot.action_features) == expected_keys
    assert set(robot.observation_features) == expected_keys  # no cameras configured
    assert all(ft is float for ft in robot.action_features.values())


def test_connect_configures_torque_and_stops_base(robot):
    arm = FakeRoArm.instances[0]
    base = FakeSerial.instances[0]
    assert robot.is_connected
    assert arm.torque == 1
    assert base.lines[0] == {"T": T_ROS_CTRL, "X": 0, "Z": 0}


def test_send_action_routes_base_and_gimbal(robot):
    base = FakeSerial.instances[0]
    sent = robot.send_action({"x.vel": 0.2, "theta.vel": 90.0, "pan.pos": 30.0, "tilt.pos": -10.0})

    ros_cmds = [
        line for line in base.lines if line["T"] == T_ROS_CTRL and line != {"T": T_ROS_CTRL, "X": 0, "Z": 0}
    ]
    assert ros_cmds[-1]["X"] == pytest.approx(0.2)
    assert ros_cmds[-1]["Z"] == pytest.approx(math.radians(90.0), abs=1e-3)

    gimbal_cmds = [line for line in base.lines if line["T"] == T_GIMBAL_CTRL]
    assert gimbal_cmds[-1]["X"] == 30.0 and gimbal_cmds[-1]["Y"] == -10.0

    assert sent["x.vel"] == pytest.approx(0.2)
    assert sent["pan.pos"] == 30.0


def test_base_velocity_is_clamped(robot):
    sent = robot.send_action({"x.vel": 5.0, "theta.vel": -720.0})
    assert sent["x.vel"] == pytest.approx(robot.config.max_linear_speed_mps)
    assert sent["theta.vel"] == pytest.approx(-robot.config.max_angular_speed_dps)


def test_arm_action_clamped_by_max_relative_target(robot):
    arm = FakeRoArm.instances[0]
    sent = robot.send_action({"arm_shoulder.pos": 50.0})
    # present position is 0, cap is 5 deg per step
    assert sent["arm_shoulder.pos"] == pytest.approx(5.0)
    shoulder_idx = ARM_JOINTS.index("shoulder")
    assert arm.commands[-1]["angles"][shoulder_idx] == pytest.approx(5.0)
    # unspecified joints hold their present position
    assert arm.commands[-1]["angles"][ARM_JOINTS.index("elbow")] == pytest.approx(0.0)


def test_arm_action_unclamped_when_disabled(fake_hardware):
    robot = WaveshareRoverArm(WaveshareRoverArmConfig(id="test", cameras={}, max_relative_target=None))
    robot.connect()
    sent = robot.send_action({"arm_shoulder.pos": 50.0})
    assert sent["arm_shoulder.pos"] == pytest.approx(50.0)
    robot.disconnect()


def test_observation_mirrors_arm_and_last_commands(robot):
    robot.send_action({"x.vel": 0.1, "pan.pos": 15.0, "arm_gripper.pos": 4.0})
    obs = robot.get_observation()
    assert obs["arm_gripper.pos"] == pytest.approx(4.0)
    assert obs["x.vel"] == pytest.approx(0.1)
    assert obs["pan.pos"] == 15.0
    assert set(obs) == set(robot.observation_features)


def test_disconnect_stops_base_and_disables_torque(robot):
    arm = FakeRoArm.instances[0]
    base = FakeSerial.instances[0]
    robot.send_action({"x.vel": 0.3})
    robot.disconnect()
    assert base.lines[-1] == {"T": T_ROS_CTRL, "X": 0, "Z": 0}
    assert arm.torque == 0
    assert base.closed
    assert not robot.is_connected


def test_make_robot_from_config_dispatch(fake_hardware):
    from lerobot.robots.utils import make_robot_from_config

    robot = make_robot_from_config(WaveshareRoverArmConfig(id="test", cameras={}))
    assert isinstance(robot, WaveshareRoverArm)
    assert robot.name == "waveshare_rover_arm"
