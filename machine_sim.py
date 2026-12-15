"""
machine_sim.py - a SIMULATED production machine (no real hardware).

It has three states:
  IDLE     - not started yet (nothing is counted)
  RUNNING  - makes parts, adds to run time
  STOPPED  - adds to downtime, logged against a reason (tool change, etc.)

Time can be sped up (speed=60 means 1 real second = 1 simulated minute),
so a whole shift can be demonstrated in a minute or two.

Used by:
  - views/oee.py          (built-in simulated machine inside the app)
  - machine_publisher.py  (publishes the same machine over MQTT)
"""

import random
import time

REASONS = [
    "Tool change",
    "Material shortage",
    "Breakdown",
    "Setup / changeover",
    "Operator break",
    "Quality check",
]

AUTO_STOP_PROB_PER_SIM_SECOND = 1.0 / 1800.0   # about one stop per 30 sim-minutes
AUTO_STOP_MIN_S = 120.0
AUTO_STOP_MAX_S = 600.0


class SimMachine:
    # If the page was not refreshed for a long time, do not "catch up" more
    # than this many real seconds (the simulation just pauses instead).
    MAX_REAL_DT_S = 10.0

    def __init__(self, ideal_cycle_s=10.0, slowdown=1.15, speed=60.0,
                 auto_events=False, seed=None):
        self.ideal_cycle_s = float(ideal_cycle_s)
        self.slowdown = max(1.0, float(slowdown))
        self.speed = float(speed)
        self.auto_events = bool(auto_events)
        self._rng = random.Random(seed)
        self.reset()

    # -- control -----------------------------------------------------------
    def reset(self):
        self.state = "IDLE"
        self.run_s = 0.0
        self.down_s = 0.0
        self.parts = 0.0
        self.downtime_by_reason = {}
        self.current_reason = None
        self._stopped_for_s = 0.0
        self._auto_stop_target_s = None
        self._last_tick = None

    def configure(self, ideal_cycle_s=None, slowdown=None, speed=None,
                  auto_events=None, now=None):
        self.tick(now)  # settle time under the old settings first
        if ideal_cycle_s is not None:
            self.ideal_cycle_s = max(0.1, float(ideal_cycle_s))
        if slowdown is not None:
            self.slowdown = max(1.0, float(slowdown))
        if speed is not None:
            self.speed = max(0.0, float(speed))
        if auto_events is not None:
            self.auto_events = bool(auto_events)

    def start(self, now=None):
        if self.state == "IDLE":
            self.state = "RUNNING"
            self._last_tick = time.time() if now is None else now

    def stop(self, reason, now=None):
        self.tick(now)
        if self.state == "RUNNING":
            self._begin_stop(reason, auto=False)

    def resume(self, now=None):
        self.tick(now)
        if self.state == "STOPPED":
            self.state = "RUNNING"
            self.current_reason = None
            self._auto_stop_target_s = None

    # -- simulation --------------------------------------------------------
    def _begin_stop(self, reason, auto):
        self.state = "STOPPED"
        self.current_reason = reason
        self._stopped_for_s = 0.0
        self._auto_stop_target_s = (
            self._rng.uniform(AUTO_STOP_MIN_S, AUTO_STOP_MAX_S) if auto else None
        )

    def tick(self, now=None):
        now = time.time() if now is None else now
        if self.state == "IDLE" or self._last_tick is None:
            self._last_tick = now
            return
        dt_real = min(max(now - self._last_tick, 0.0), self.MAX_REAL_DT_S)
        self._last_tick = now
        dt = dt_real * self.speed
        if dt <= 0:
            return

        if self.state == "RUNNING" and self.auto_events:
            p = 1.0 - (1.0 - AUTO_STOP_PROB_PER_SIM_SECOND) ** dt
            if self._rng.random() < p:
                self._begin_stop(self._rng.choice(REASONS), auto=True)

        if self.state == "RUNNING":
            self.run_s += dt
            self.parts += dt / (self.ideal_cycle_s * self.slowdown)
        else:  # STOPPED
            self.down_s += dt
            self._stopped_for_s += dt
            reason = self.current_reason or "Unspecified"
            self.downtime_by_reason[reason] = self.downtime_by_reason.get(reason, 0.0) + dt
            if (self._auto_stop_target_s is not None
                    and self._stopped_for_s >= self._auto_stop_target_s):
                self.state = "RUNNING"
                self.current_reason = None
                self._auto_stop_target_s = None

    # -- data out ----------------------------------------------------------
    def snapshot(self):
        return {
            "state": self.state,
            "run_s": round(self.run_s, 1),
            "down_s": round(self.down_s, 1),
            "parts": int(self.parts),
            "ideal_cycle_s": self.ideal_cycle_s,
            "reason": self.current_reason,
            "downtime_by_reason": {k: round(v, 1) for k, v in self.downtime_by_reason.items()},
            "ts": time.time(),
        }
