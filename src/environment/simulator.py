"""Lifecycle management for the native PX4 SIH simulator."""

import os
from pathlib import Path
import signal
import subprocess
import tempfile


class Simulator:
    def __init__(self, px4_path=None, speed_factor=1.0):
        project_root = Path(__file__).resolve().parents[2]
        self.px4_path = Path(px4_path or project_root / "third_party/PX4-Autopilot").resolve()
        self.speed_factor = speed_factor
        self.process = None
        self._log = None
        self.last_output = ""

    def start(self):
        if self.process is not None:
            raise RuntimeError("PX4 is already running")
        if not (self.px4_path / "Makefile").is_file():
            raise FileNotFoundError(f"PX4-Autopilot checkout required at {self.px4_path}")

        self.last_output = ""
        self._log = tempfile.TemporaryFile(mode="w+b")
        try:
            build = self.px4_path / "build/px4_sitl_sih"
            executable = build / "bin/px4"
            self.prebuilt = executable.is_file() and (build / "rootfs/etc").exists()
            command = [str(executable), "-d"] if self.prebuilt else ["make", "px4_sitl_sih", "sihsim_quadx"]
            self.process = subprocess.Popen(
                command,
                cwd=build / "rootfs" if self.prebuilt else self.px4_path,
                env={**os.environ, "PX4_SIM_MODEL": "sihsim_quadx", "PX4_SIMULATOR": "sihsim",
                     "PX4_SIM_SPEED_FACTOR": str(self.speed_factor),
                     "PX4_PARAM_SIH_WIND_N": "0", "PX4_PARAM_SIH_WIND_E": "0",
                     "PX4_PARAM_SIH_MASS": "1.0",
                     "CCACHE_DISABLE": "1"},
                stdin=subprocess.PIPE,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            self.close()
            raise

    def check_running(self):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("PX4 SIH is not running.\n" + self.recent_output())

    def recent_output(self):
        if self._log is None:
            return self.last_output
        # pread leaves the child's current write offset untouched.
        size = os.fstat(self._log.fileno()).st_size
        return os.pread(self._log.fileno(), min(size, 8192), max(0, size - 8192)).decode(errors="replace")

    def close(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            if self.process.stdin is not None:
                self.process.stdin.close()
            self.process = None
        if self._log is not None:
            self.last_output = self.recent_output()
            self._log.close()
            self._log = None
