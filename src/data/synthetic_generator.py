"""Deterministic synthetic industrial sensor dataset generator.

NOTE: Generated values and illustrative machine thresholds are for educational
and portfolio demonstration only. They do NOT represent validated plant physics
or universal industrial standards.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_RANDOM_SEED, DOCS_DIR, ILLUSTRATIVE_SENSOR_RANGES

SYNTHETIC_SOURCE_LABEL = "synthetic_demo"
DEFAULT_SYNTHETIC_START = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)


@dataclass(frozen=True)
class DemoMachineSpec:
    """Configuration for a synthetic demo machine and failure scenario."""

    machine_id: str
    name: str
    machine_type: str
    location: str
    scenario: str
    notes: str


DEMO_MACHINES: tuple[DemoMachineSpec, ...] = (
    DemoMachineSpec(
        machine_id="M-101",
        name="Coolant Pump Alpha",
        machine_type="Centrifugal Pump",
        location="Line A",
        scenario="overheating",
        notes="Synthetic demo unit simulating gradual thermal buildup.",
    ),
    DemoMachineSpec(
        machine_id="M-102",
        name="Drive Motor Bravo",
        machine_type="Induction Motor",
        location="Line B",
        scenario="abnormal_vibration",
        notes="Synthetic demo unit simulating progressive bearing vibration.",
    ),
    DemoMachineSpec(
        machine_id="M-103",
        name="Compressor Charlie",
        machine_type="Rotary Compressor",
        location="Line C",
        scenario="voltage_instability",
        notes="Synthetic demo unit simulating supply voltage instability.",
    ),
    DemoMachineSpec(
        machine_id="M-104",
        name="Conveyor Drive Delta",
        machine_type="Gearmotor",
        location="Line D",
        scenario="normal",
        notes="Synthetic demo reference unit operating within nominal bounds.",
    ),
)


def default_sensor_config() -> dict[str, dict[str, Any]]:
    """Return serializable units and illustrative thresholds per sensor."""
    return {
        name: {
            "unit": spec.unit,
            "plausible_min": spec.plausible_min,
            "plausible_max": spec.plausible_max,
            "warn_low": spec.warn_low,
            "warn_high": spec.warn_high,
            "illustrative_only": True,
        }
        for name, spec in ILLUSTRATIVE_SENSOR_RANGES.items()
    }


def _generate_machine_series(
    spec: DemoMachineSpec,
    *,
    rng: np.random.Generator,
    start_time: datetime,
    periods: int,
    freq_minutes: int,
) -> pd.DataFrame:
    """Generate chronologically ordered time-correlated rows for one machine."""
    timestamps = [
        start_time + timedelta(minutes=freq_minutes * i) for i in range(periods)
    ]
    idx = np.arange(periods, dtype=float)
    # Realistic slow operating-mode load cycle
    load = 62.0 + 8.0 * np.sin(2 * np.pi * idx / 48.0) + rng.normal(0.0, 1.5, periods)
    load = np.clip(load, 25.0, 95.0)

    temperature = 58.0 + 0.12 * (load - 60.0) + rng.normal(0.0, 0.9, periods)
    vibration = 1.9 + 0.015 * (load - 60.0) + rng.normal(0.0, 0.15, periods)
    voltage = 230.0 + rng.normal(0.0, 1.4, periods)
    current = 9.2 + 0.09 * (load - 60.0) + rng.normal(0.0, 0.25, periods)
    rpm = 1450.0 - 0.8 * (load - 60.0) + rng.normal(0.0, 5.0, periods)
    labels = np.array(["normal"] * periods, dtype=object)

    # Start abnormal progression in the final ~30% of the timeline
    onset = max(1, int(periods * 0.65))
    fault_len = periods - onset
    ramp = np.linspace(0.0, 1.0, fault_len)

    if spec.scenario == "overheating":
        temperature[onset:] += 36.0 * ramp + rng.normal(0.0, 0.8, fault_len)
        current[onset:] += 3.2 * ramp
        load[onset:] = np.clip(load[onset:] + 10.0 * ramp, 25.0, 100.0)
        labels[onset + max(1, fault_len // 3) :] = "overheating"
    elif spec.scenario == "abnormal_vibration":
        vibration[onset:] += 4.6 * (ramp**1.2) + rng.normal(0.0, 0.25, fault_len)
        rpm[onset:] -= 95.0 * ramp + rng.normal(0.0, 18.0, fault_len)
        temperature[onset:] += 9.0 * ramp
        labels[onset + max(1, fault_len // 3) :] = "abnormal_vibration"
    elif spec.scenario == "voltage_instability":
        oscillation = 28.0 * np.sin(np.linspace(0, 6 * np.pi, fault_len))
        voltage[onset:] += oscillation - 14.0 * ramp + rng.normal(0.0, 4.0, fault_len)
        current[onset:] += np.abs(oscillation) * 0.22 + 2.5 * ramp
        rpm[onset:] -= 70.0 * ramp + rng.normal(0.0, 14.0, fault_len)
        labels[onset + max(1, fault_len // 3) :] = "voltage_instability"

    return pd.DataFrame(
        {
            "timestamp": pd.Series(timestamps).dt.strftime("%Y-%m-%d %H:%M:%S%z"),
            "machine_id": spec.machine_id,
            "temperature": np.round(temperature, 2),
            "vibration": np.round(np.clip(vibration, 0.1, None), 2),
            "voltage": np.round(np.clip(voltage, 50.0, None), 2),
            "current": np.round(np.clip(current, 0.5, None), 2),
            "rpm": np.round(np.clip(rpm, 100.0, None), 1),
            "load": np.round(np.clip(load, 0.0, 100.0), 2),
            "failure_label": labels,
        }
    )


def generate_synthetic_sensor_data(
    *,
    seed: int = DEFAULT_RANDOM_SEED,
    start_time: datetime = DEFAULT_SYNTHETIC_START,
    periods_per_machine: int = 180,
    freq_minutes: int = 5,
    machines: tuple[DemoMachineSpec, ...] = DEMO_MACHINES,
) -> pd.DataFrame:
    """Generate a reproducible multi-machine synthetic sensor DataFrame."""
    if periods_per_machine < 10:
        raise ValueError("periods_per_machine must be at least 10.")
    if freq_minutes < 1:
        raise ValueError("freq_minutes must be at least 1.")

    rng = np.random.default_rng(seed)
    frames = [
        _generate_machine_series(
            spec,
            rng=rng,
            start_time=start_time,
            periods=periods_per_machine,
            freq_minutes=freq_minutes,
        )
        for spec in machines
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    return combined


def export_sample_csv(
    output_path: Path | None = None,
    *,
    seed: int = DEFAULT_RANDOM_SEED,
    periods_per_machine: int = 60,
) -> Path:
    """Write a compact reproducible synthetic sample CSV for demos/tests."""
    target = output_path or (DOCS_DIR / "sample_sensor_data.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_sensor_data(
        seed=seed, periods_per_machine=periods_per_machine
    )
    df.to_csv(target, index=False)
    return target
