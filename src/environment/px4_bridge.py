"""MAVLink connection to the local PX4 SIH instance."""

import time

import numpy as np
from pymavlink import mavutil


class PX4Bridge:
    def __init__(self):
        self.connection = mavutil.mavlink_connection("udpin:127.0.0.1:14540", source_system=245)
        self.ground_truth = mavutil.mavlink_connection("udpin:127.0.0.1:19410", source_system=245)
        self.messages = {}
        self.last_received = {}
        self._velocity_sample = None
        self._acceleration = np.zeros(3, dtype=np.float32)
        self._command_sample = None
        self._command_acceleration = np.zeros(3, dtype=np.float32)

    def receive(self, timeout=0.0):
        message = self.connection.recv_match(blocking=timeout > 0, timeout=timeout)
        if message is not None:
            name = message.get_type()
            self.messages[name] = message
            self.last_received[name] = time.monotonic()
            if name == "LOCAL_POSITION_NED":
                velocity = np.array([message.vx, message.vy, message.vz], dtype=np.float32)
                if np.isfinite(velocity).all():
                    if self._velocity_sample is not None:
                        old_time, old_velocity = self._velocity_sample
                        dt = (message.time_boot_ms - old_time) / 1000
                        if 0 < dt < 0.5:
                            alpha = 1 - np.exp(-dt / 0.15)
                            self._acceleration += alpha * ((velocity - old_velocity) / dt - self._acceleration)
                    self._velocity_sample = (message.time_boot_ms, velocity)
            elif name == "POSITION_TARGET_LOCAL_NED":
                command = np.array([message.afx, message.afy, message.afz], dtype=np.float32)
                ignore_acceleration = (mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                                       mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
                                       mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE)
                if not message.type_mask & ignore_acceleration and np.isfinite(command).all():
                    if self._command_sample is None:
                        self._command_acceleration = command.copy()
                    else:
                        dt = (message.time_boot_ms - self._command_sample) / 1000
                        if 0 < dt < 0.5:
                            alpha = 1 - np.exp(-dt / 0.15)
                            self._command_acceleration += alpha * (command - self._command_acceleration)
                    self._command_sample = message.time_boot_ms
        self.read_ground_truth()
        return message

    def wait_for(self, predicate, timeout, check_running):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            check_running()
            message = self.receive(0.02)
            if message is not None and predicate(message):
                return message
        raise TimeoutError("Timed out waiting for PX4 telemetry or acknowledgement")

    def connect(self, check_running, timeout=300):
        heartbeat = self.wait_for(
            lambda msg: msg.get_type() == "HEARTBEAT" and msg.autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4,
            timeout, check_running,
        )
        self.connection.target_system = heartbeat.get_srcSystem()
        self.connection.target_component = heartbeat.get_srcComponent()

    def command(self, command, params, check_running):
        self.connection.mav.command_long_send(
            self.connection.target_system, self.connection.target_component,
            command, 0, *params,
        )
        ack = self.wait_for(
            lambda msg: msg.get_type() == "COMMAND_ACK" and msg.command == command,
            5, check_running,
        )
        if ack.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"PX4 rejected command {command}: {ack.result}")

    def set_message_rate(self, message_id, hz, check_running):
        self.command(mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                     [message_id, 1_000_000 / hz, 0, 0, 0, 0, 0], check_running)

    def send_position(self, position, acceleration):
        # NED position, zero velocity feedforward, acceleration feedforward, yaw = 0.
        self.connection.mav.set_position_target_local_ned_send(
            0, self.connection.target_system, self.connection.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE,
            *map(float, position), 0.0, 0.0, 0.0,
            *map(float, acceleration), 0.0, 0.0,
        )

    def enter_offboard(self, check_running):
        self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                     [mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6, 0, 0, 0, 0, 0],
                     check_running)

    def arm(self, check_running):
        self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                     [1, 0, 0, 0, 0, 0, 0], check_running)

    def set_parameter(self, name, value, check_running):
        self.connection.mav.param_set_send(
            self.connection.target_system, self.connection.target_component,
            name.encode(), float(value), mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
        )
        reply = self.wait_for(
            lambda msg: msg.get_type() == "PARAM_VALUE" and msg.param_id == name,
            5, check_running,
        )
        if not np.isclose(reply.param_value, value):
            raise RuntimeError(f"PX4 parameter {name} is {reply.param_value}, expected {value}")

    def state(self):
        message = self.messages.get("LOCAL_POSITION_NED")
        if message is None or time.monotonic() - self.last_received["LOCAL_POSITION_NED"] > 0.5:
            raise RuntimeError("Missing or stale PX4 local position")
        state = np.array([message.x, message.y, message.z, message.vx, message.vy, message.vz], dtype=np.float32)
        if not np.isfinite(state).all():
            raise RuntimeError("PX4 returned non-finite local position or velocity")
        return state

    def acceleration_features(self):
        """Filtered combined acceleration setpoint and measured-velocity innovation."""
        if self._command_sample is None or self._velocity_sample is None:
            raise RuntimeError("Missing PX4 acceleration setpoint or velocity history")
        if abs(self._command_sample - self._velocity_sample[0]) > 500:
            raise RuntimeError("PX4 acceleration telemetry is stale")
        command = self._command_acceleration
        innovation = self._acceleration - command
        return np.clip(np.concatenate((command, innovation)), -5, 5).astype(np.float32)

    def is_offboard_armed(self):
        heartbeat = self.messages.get("HEARTBEAT")
        return bool(heartbeat and time.monotonic() - self.last_received["HEARTBEAT"] < 3
                    and heartbeat.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                    and (heartbeat.custom_mode >> 16) & 0xff == 6)

    def read_ground_truth(self):
        """Read the latest SIH truth packet, keeping its global frame explicit."""
        while True:
            message = self.ground_truth.recv_match(blocking=False)
            if message is None:
                break
            if message.get_type() == "HIL_STATE_QUATERNION":
                self.messages["SIH_TRUTH"] = message
                self.last_received["SIH_TRUTH"] = time.monotonic()
        message = self.messages.get("SIH_TRUTH")
        if message is None or time.monotonic() - self.last_received["SIH_TRUTH"] > 0.5:
            return None
        return {
            "time_usec": message.time_usec,
            "latitude_deg": message.lat / 1e7,
            "longitude_deg": message.lon / 1e7,
            "altitude_m": message.alt / 1000,
            "velocity_ned": [message.vx / 100, message.vy / 100, message.vz / 100],
        }

    def close(self):
        self.connection.close()
        self.ground_truth.close()
