"""Tests for deterministic rule-based root-cause hypothesis scoring (Issue #17)."""

from __future__ import annotations

from src.data.synthetic_generator import generate_synthetic_sensor_data
from src.forensics.root_cause import score_root_cause_hypotheses
from src.services import investigation_service, monitoring_service


def _machine_df(machine_id: str):
    df = generate_synthetic_sensor_data(seed=42, periods_per_machine=180)
    return df[df["machine_id"] == machine_id].copy().reset_index(drop=True)


def test_overheating_vibration_and_voltage_rules_rank_correctly() -> None:
    """Each synthetic failure mode ranks its matching hypothesis #1."""
    res_heat = score_root_cause_hypotheses(_machine_df("M-101"))
    assert res_heat["hypotheses"][0]["hypothesis_id"] == "H1_OVERHEATING"
    assert "possible hypothesis" in res_heat["hypotheses"][0]["status_label"].lower()

    res_vib = score_root_cause_hypotheses(_machine_df("M-102"))
    assert res_vib["hypotheses"][0]["hypothesis_id"] == "H2_ABNORMAL_VIBRATION"

    res_volt = score_root_cause_hypotheses(_machine_df("M-103"))
    assert res_volt["hypotheses"][0]["hypothesis_id"] == "H3_VOLTAGE_INSTABILITY"


def test_contradiction_and_data_quality_penalties_reduce_score() -> None:
    """Attached contradicting evidence and missing/gap quality issues lower score."""
    df = _machine_df("M-101")
    clean = score_root_cause_hypotheses(df, data_quality={"missingness_pct": 0.0})
    clean_score = clean["hypotheses"][0]["score"]

    penalized = score_root_cause_hypotheses(
        df,
        attached_evidence=[
            {
                "id": 99,
                "stance": "contradicting",
                "description": "Thermocouple failed calibration check.",
            }
        ],
        data_quality={
            "missingness_pct": 35.0,
            "time_gap_count": 2,
            "flatline_count": 1,
        },
    )
    top = penalized["hypotheses"][0]
    assert top["contradiction_penalty"] > 0
    assert top["data_quality_penalty"] > 0
    assert top["score"] < clean_score
    assert top["contradicting_evidence"]
    assert top["missing_evidence"]


def test_generate_case_hypotheses_service(temp_db_url: str) -> None:
    """Service generates ranked hypotheses and disclaimer for a stored case."""
    monitoring_service.seed_synthetic_demo_dataset(database_url=temp_db_url)
    mon = monitoring_service.get_monitoring_payload("M-101", database_url=temp_db_url)
    start = mon["readings_df"]["timestamp"].min().to_pydatetime()
    end = mon["readings_df"]["timestamp"].max().to_pydatetime()

    case = investigation_service.create_case(
        machine_id="M-101",
        title="M-101 Thermal Event",
        incident_start=start,
        incident_end=end,
        database_url=temp_db_url,
    )
    out = investigation_service.generate_case_hypotheses(
        case["id"], database_url=temp_db_url
    )
    assert out["hypotheses"][0]["hypothesis_id"] == "H1_OVERHEATING"
    assert "never prove physical root cause" in out["disclaimer"].lower()
