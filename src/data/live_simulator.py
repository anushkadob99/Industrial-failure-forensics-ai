"""Configurable real-time simulated IoT sensor telemetry engine (no hardware required)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from src.config import DEFAULT_RANDOM_SEED, ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS

SIMULATED_LIVE_SOURCE_LABEL = "simulated_live"
SIMULATED_LIVE_CHANNEL = "live_sim"

SIMULATION_FAULT_PROFILES: tuple[str, ...] = (
    "normal",
    "overheating",
    "abnormal_vibration",
    "voltage_instability",
    "overload_current",
)


@dataclass(frozen=True)
class MachineSimulationProfile:
    """Nominal baseline operating center and noise scale per machine type."""

    profile_name: str
    temp_base: float
    vib_base: float
    volt_base: float
    current_base: float
    rpm_base: float
    load_base: float


DEFAULT_MACHINE_SIM_PROFILES: dict[str, MachineSimulationProfile] = {
    "Centrifugal Pump": MachineSimulationProfile(
        "Centrifugal Pump", 58.0, 1.85, 230.0, 9.2, 1450.0, 62.0
    ),
    "Induction Motor": MachineSimulationProfile(
        "Induction Motor", 61.0, 2.05, 230.0, 10.4, 1465.0, 65.0
    ),
    "Rotary Compressor": MachineSimulationProfile(
        "Rotary Compressor", 64.0, 2.15, 230.0, 11.2, 1435.0, 68.0
    ),
    "Gearmotor": MachineSimulationProfile(
        "Gearmotor", 56.0, 1.75, 230.0, 8.6, 1455.0, 58.0
    ),
    "Default": MachineSimulationProfile(
        "Default", 59.0, 1.95, 230.0, 9.5, 1450.0, 62.0
    ),
}


def resolve_machine_profile(machine_type: str | None) -> MachineSimulationProfile:
    """Resolve simulation baseline from machine type cleanly."""
    if not machine_type:
        return DEFAULT_MACHINE_SIM_PROFILES["Default"]
    return DEFAULT_MACHINE_SIM_PROFILES.get(
        machine_type.strip(), DEFAULT_MACHINE_SIM_PROFILES["Default"]
    )


def evaluate_simulated_thresholds(
    reading: dict[str, Any],
    sensor_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return any warning threshold breaches on a single live telemetry dictionary."""
    cfg = sensor_config if isinstance(sensor_config, dict) else {}
    breaches: list[dict[str, Any]] = []
    for sensor in SENSOR_COLUMNS:
        val = reading.get(sensor)
        if val is None:
            continue
        fval = float(val)
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        entry = cfg.get(sensor) if isinstance(cfg.get(sensor), dict) else {}
        w_high = entry.get("warn_high", spec.warn_high)
        w_low = entry.get("warn_low", spec.warn_low)
        unit = str(entry.get("unit") or spec.unit)
        if w_high is not None and fval > float(w_high):
            breaches.append(
                {
                    "sensor": sensor,
                    "value": round(fval, 3),
                    "bound": "warn_high",
                    "limit": round(float(w_high), 3),
                    "unit": unit,
                }
            )
        elif w_low is not None and fval < float(w_low):
            breaches.append(
                {
                    "sensor": sensor,
                    "value": round(fval, 3),
                    "bound": "warn_low",
                    "limit": round(float(w_low), 3),
                    "unit": unit,
                }
            )
    return breaches


@dataclass
class LiveTelemetrySimulator:
    """Deterministic multi-channel live sensor telemetry generator (software simulation)."""

    seed: int = DEFAULT_RANDOM_SEED
    step_interval_seconds: int = 5
    _step_counts: dict[str, int] = field(default_factory=dict)
    _fault_steps: dict[str, int] = field(default_factory=dict)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def reset_machine(self, machine_id: str) -> None:
        """Reset step and fault progression counters for one machine."""
        self._step_counts.pop(machine_id, None)
        self._fault_steps.pop(machine_id, None)

    def next_reading(
        self,
        machine_id: str,
        *,
        machine_type: str | None = None,
        operating_mode: str = "normal",
        fault_profile: str = "normal",
        fault_severity: float = 1.0,
        sensor_config: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Generate one timestamped simulated telemetry tick with explicit provenance."""
        clean_id = machine_id.strip()
        if not clean_id:
            raise ValueError("machine_id cannot be empty.")
        if fault_profile not in SIMULATION_FAULT_PROFILES:
            raise ValueError(
                f"Invalid fault_profile '{fault_profile}'. "
                f"Expected one of: {', '.join(SIMULATION_FAULT_PROFILES)}."
            )

        step = self._step_counts.get(clean_id, 0)
        self._step_counts[clean_id] = step + 1

        ts = timestamp or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        else:
            ts = ts.astimezone(UTC)

        profile = resolve_machine_profile(machine_type)
        phase = 2.0 * math.pi * (step % 48) / 48.0

        load = profile.load_base + 7.5 * math.sin(phase) + float(self._rng.normal(0.0, 1.3))
        load = float(np.clip(load, 20.0, 98.0))

        temperature = profile.temp_base + 0.14 * (load - profile.load_base) + float(self._rng.normal(0.0, 0.8))
        vibration = profile.vib_base + 0.018 * (load - profile.load_base) + float(self._rng.normal(0.0, 0.12))
        voltage = profile.volt_base + float(self._rng.normal(0.0, 1.3))
        current = profile.current_base + 0.10 * (load - profile.load_base) + float(self._rng.normal(0.0, 0.22))
        rpm = profile.rpm_base - 0.85 * (load - profile.load_base) + float(self._rng.normal(0.0, 4.5))

        is_abnormal_active = operating_mode.strip().lower() == "abnormal" and fault_profile != "normal"
        active_label = "normal"

        if is_abnormal_active:
            f_step = self._fault_steps.get(clean_id, 0) + 1
            self._fault_steps[clean_id] = f_step
            ramp = min(1.5, 0.35 + 0.12 * f_step) * float(np.clip(fault_severity, 0.3, 2.5))

            if fault_profile == "overheating":
                temperature += 28.0 * ramp + float(self._rng.normal(0.0, 0.7))
                current += 3.2 * ramp
                load = min(100.0, load + 8.0 * ramp)
                active_label = "overheating"
            elif fault_profile == "abnormal_vibration":
                vibration += 3.6 * ramp + float(self._rng.normal(0.0, 0.2))
                rpm -= 75.0 * ramp
                temperature += 6.0 * ramp
                active_label = "abnormal_vibration"
            elif fault_profile == "voltage_instability":
                osc = 26.0 * math.sin(f_step * 1.4) * ramp
                voltage += osc - 12.0 * ramp + float(self._rng.normal(0.0, 3.0))
                current += abs(osc) * 0.18 + 2.2 * ramp
                rpm -= 55.0 * ramp
                active_label = "voltage_instability"
            elif fault_profile == "overload_current":
                load = min(105.0, load + 28.0 * ramp)
                current += 9.5 * ramp + float(self._rng.normal(0.0, 0.4))
                temperature += 18.0 * ramp
                rpm -= 120.0 * ramp
                active_label = "overheating"
        else:
            self._fault_steps[clean_id] = 0

        reading: dict[str, Any] = {
            "timestamp": ts,
            "machine_id": clean_id,
            "device_channel": SIMULATED_LIVE_CHANNEL,
            "source_label": SIMULATED_LIVE_SOURCE_LABEL,
            "is_simulated": True,
            "temperature": round(max(10.0, temperature), 2),
            "vibration": round(max(0.1, vibration), 2),
            "voltage": round(max(50.0, voltage), 2),
            "current": round(max(0.5, current), 2),
            "rpm": round(max(100.0, rpm), 1),
            "load": round(float(np.clip(load, 0.0, 120.0)), 2),
            "failure_label": active_label,
            "fault_profile": fault_profile if is_abnormal_active else "normal",
        }
        breaches = evaluate_simulated_thresholds(reading, sensor_config=sensor_config)
        reading["threshold_breaches"] = breaches
        reading["breach_count"] = len(breaches)
        return reading

    def generate_batch(
        self,
        machine_id: str,
        *,
        count: int = 10,
        machine_type: str | None = None,
        operating_mode: str = "normal",
        fault_profile: str = "normal",
        fault_severity: float = 1.0,
        sensor_config: dict[str, Any] | None = None,
        start_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Generate a chronologically spaced batch of simulated live ticks."""
        if count < 1:
            raise ValueError("count must be at least 1.")
        base_ts = start_time or (
            datetime.now(UTC) - timedelta(seconds=self.step_interval_seconds * count)
        )
        return [
            self.next_reading(
                machine_id,
                machine_type=machine_type,
                operating_mode=operating_mode,
                fault_profile=fault_profile,
                fault_severity=fault_severity,
                sensor_config=sensor_config,
                timestamp=base_ts + timedelta(seconds=self.step_interval_seconds * i),
            )
            for i in range(count)
        ]
