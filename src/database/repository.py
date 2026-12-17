"""Repository data-access functions for all 9 Forensics SQLite tables."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.database.models import (
    Anomaly,
    AppUser,
    AuditLog,
    DataImport,
    GeneratedReport,
    Investigation,
    InvestigationEvidence,
    Machine,
    MaintenanceRecommendation,
    MaintenanceRecord,
    ModelRun,
    SensorReading,
    WorkOrder,
    utc_now,
)


class RepositoryError(Exception):
    """Base exception for database repository errors."""


class RecordNotFoundError(RepositoryError):
    """Raised when an expected database record does not exist."""


class DuplicateRecordError(RepositoryError):
    """Raised when a unique constraint prevents inserting a duplicate record."""


class ForeignKeyViolationError(RepositoryError):
    """Raised when a referenced parent record does not exist."""


class DeleteRestrictedError(RepositoryError):
    """Raised when deleting a record is blocked by dependent child records."""


def _commit_or_rollback(session: Session, action: str) -> None:
    """Commit the current transaction or rollback and raise a typed error."""
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        msg = str(exc.orig or exc).lower()
        if "unique constraint" in msg or "unique" in msg:
            raise DuplicateRecordError(f"Duplicate record while trying to {action}.") from exc
        if "foreign key" in msg:
            raise ForeignKeyViolationError(
                f"Invalid or restricted foreign key while trying to {action}."
            ) from exc
        raise RepositoryError(f"Integrity error while trying to {action}: {exc}") from exc


# ---------------------------------------------------------------------------
# Machines
# ---------------------------------------------------------------------------
def create_machine(
    session: Session,
    *,
    machine_id: str,
    name: str,
    machine_type: str,
    location: str | None = None,
    installation_date: Any | None = None,
    sensor_config_json: dict[str, Any] | None = None,
    notes: str | None = None,
    enabled: bool = True,
) -> Machine:
    """Register a new machine and persist it."""
    machine = Machine(
        machine_id=machine_id.strip(),
        name=name.strip(),
        machine_type=machine_type.strip(),
        location=location.strip() if location else None,
        installation_date=installation_date,
        sensor_config_json=sensor_config_json,
        notes=notes,
        enabled=enabled,
    )
    session.add(machine)
    _commit_or_rollback(session, f"create machine '{machine_id}'")
    session.refresh(machine)
    return machine


def get_machine(session: Session, machine_id: str) -> Machine | None:
    """Retrieve a machine by business `machine_id` or return None."""
    stmt = select(Machine).where(Machine.machine_id == machine_id)
    return session.scalar(stmt)


def list_machines(
    session: Session, *, enabled_only: bool = False
) -> list[Machine]:
    """List registered machines ordered by `machine_id`."""
    stmt = select(Machine).order_by(Machine.machine_id.asc())
    if enabled_only:
        stmt = stmt.where(Machine.enabled.is_(True))
    return list(session.scalars(stmt).all())


def update_machine(
    session: Session, machine_id: str, **fields: Any
) -> Machine:
    """Update allowed fields on an existing machine."""
    machine = get_machine(session, machine_id)
    if machine is None:
        raise RecordNotFoundError(f"Machine '{machine_id}' not found.")
    allowed = {
        "name",
        "machine_type",
        "location",
        "installation_date",
        "sensor_config_json",
        "notes",
        "enabled",
    }
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported machine update field: '{key}'")
        setattr(machine, key, value)
    _commit_or_rollback(session, f"update machine '{machine_id}'")
    session.refresh(machine)
    return machine


def set_machine_enabled(
    session: Session, machine_id: str, *, enabled: bool
) -> Machine:
    """Enable or archive a machine without deleting historical records."""
    return update_machine(session, machine_id, enabled=enabled)


def delete_machine(session: Session, machine_id: str) -> None:
    """Delete a machine only if no dependent records block removal."""
    machine = get_machine(session, machine_id)
    if machine is None:
        raise RecordNotFoundError(f"Machine '{machine_id}' not found.")
    session.delete(machine)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise DeleteRestrictedError(
            f"Cannot delete machine '{machine_id}' because dependent records exist. "
            "Archive it instead by setting enabled=False."
        ) from exc


# ---------------------------------------------------------------------------
# Data Imports
# ---------------------------------------------------------------------------
def create_data_import(
    session: Session,
    *,
    filename: str,
    source_label: str,
    checksum: str,
    total_rows: int = 0,
    accepted_rows: int = 0,
    flagged_rows: int = 0,
    rejected_rows: int = 0,
) -> DataImport:
    """Create a data import audit record."""
    record = DataImport(
        filename=filename,
        source_label=source_label,
        checksum=checksum,
        total_rows=total_rows,
        accepted_rows=accepted_rows,
        flagged_rows=flagged_rows,
        rejected_rows=rejected_rows,
    )
    session.add(record)
    _commit_or_rollback(session, f"create data import '{filename}'")
    session.refresh(record)
    return record


def get_data_import(session: Session, import_id: int) -> DataImport | None:
    """Retrieve a data import by primary key."""
    return session.get(DataImport, import_id)


def get_data_import_by_checksum(
    session: Session, checksum: str
) -> DataImport | None:
    """Look up an import batch by SHA-256 checksum."""
    stmt = select(DataImport).where(DataImport.checksum == checksum)
    return session.scalar(stmt)


def list_data_imports(
    session: Session, *, source_label: str | None = None
) -> list[DataImport]:
    """List data import batches newest first."""
    stmt = select(DataImport).order_by(DataImport.imported_at.desc(), DataImport.id.desc())
    if source_label is not None:
        stmt = stmt.where(DataImport.source_label == source_label)
    return list(session.scalars(stmt).all())


# ---------------------------------------------------------------------------
# Sensor Readings
# ---------------------------------------------------------------------------
def bulk_create_sensor_readings(
    session: Session, readings: Sequence[dict[str, Any]]
) -> list[SensorReading]:
    """Insert a batch of sensor reading dictionaries inside one transaction."""
    objs = [SensorReading(**row) for row in readings]
    session.add_all(objs)
    _commit_or_rollback(session, "bulk insert sensor readings")
    return objs


def list_sensor_readings(
    session: Session,
    *,
    machine_id: str | None = None,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    device_channel: str | None = None,
    limit: int | None = None,
) -> list[SensorReading]:
    """Query sensor readings chronologically with optional machine/time filters."""
    stmt = select(SensorReading).order_by(
        SensorReading.timestamp.asc(), SensorReading.id.asc()
    )
    if machine_id is not None:
        stmt = stmt.where(SensorReading.machine_id == machine_id)
    if start_ts is not None:
        stmt = stmt.where(SensorReading.timestamp >= start_ts)
    if end_ts is not None:
        stmt = stmt.where(SensorReading.timestamp <= end_ts)
    if device_channel is not None:
        stmt = stmt.where(SensorReading.device_channel == device_channel)
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt).all())


def count_sensor_readings(
    session: Session, *, machine_id: str | None = None
) -> int:
    """Count stored sensor readings optionally filtered by machine."""
    stmt = select(func.count(SensorReading.id))
    if machine_id is not None:
        stmt = stmt.where(SensorReading.machine_id == machine_id)
    return int(session.scalar(stmt) or 0)


def get_latest_reading_timestamp(
    session: Session, *, machine_id: str | None = None
) -> datetime | None:
    """Return the newest reading timestamp globally or for a machine."""
    stmt = select(func.max(SensorReading.timestamp))
    if machine_id is not None:
        stmt = stmt.where(SensorReading.machine_id == machine_id)
    return session.scalar(stmt)


def find_existing_reading_keys(
    session: Session,
    machine_ids: Sequence[str],
) -> set[tuple[str, str, datetime]]:
    """Return existing (machine_id, device_channel, timestamp_utc) keys."""
    if not machine_ids:
        return set()
    stmt = select(
        SensorReading.machine_id,
        SensorReading.device_channel,
        SensorReading.timestamp,
    ).where(SensorReading.machine_id.in_(list(set(machine_ids))))
    rows = session.execute(stmt).all()
    keys: set[tuple[str, str, datetime]] = set()
    for m_id, ch, ts in rows:
        ts_utc = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
        keys.add((m_id, ch, ts_utc))
    return keys


# ---------------------------------------------------------------------------
# Model Runs & Anomalies
# ---------------------------------------------------------------------------
def create_model_run(
    session: Session,
    *,
    model_name: str,
    model_version: str,
    machine_id: str | None = None,
    random_seed: int | None = None,
    train_start: datetime | None = None,
    train_end: datetime | None = None,
    feature_schema_json: dict[str, Any] | None = None,
    metrics_json: dict[str, Any] | None = None,
    artifact_path: str | None = None,
) -> ModelRun:
    """Persist metadata and metrics for a trained/evaluated model run."""
    run = ModelRun(
        machine_id=machine_id,
        model_name=model_name,
        model_version=model_version,
        random_seed=random_seed,
        train_start=train_start,
        train_end=train_end,
        feature_schema_json=feature_schema_json,
        metrics_json=metrics_json,
        artifact_path=artifact_path,
    )
    session.add(run)
    _commit_or_rollback(session, f"create model run '{model_name}'")
    session.refresh(run)
    return run


def get_model_run(session: Session, run_id: int) -> ModelRun | None:
    """Retrieve a model run by ID."""
    return session.get(ModelRun, run_id)


def list_model_runs(
    session: Session,
    *,
    machine_id: str | None = None,
    model_name: str | None = None,
) -> list[ModelRun]:
    """List model runs newest first."""
    stmt = select(ModelRun).order_by(ModelRun.created_at.desc(), ModelRun.id.desc())
    if machine_id is not None:
        stmt = stmt.where(ModelRun.machine_id == machine_id)
    if model_name is not None:
        stmt = stmt.where(ModelRun.model_name == model_name)
    return list(session.scalars(stmt).all())


def bulk_create_anomalies(
    session: Session, anomalies: Sequence[dict[str, Any]]
) -> list[Anomaly]:
    """Persist detected anomaly records inside one transaction."""
    objs = [Anomaly(**row) for row in anomalies]
    session.add_all(objs)
    _commit_or_rollback(session, "bulk insert anomalies")
    return objs


def get_anomaly(session: Session, anomaly_id: int) -> Anomaly | None:
    """Retrieve an anomaly by primary key."""
    return session.get(Anomaly, anomaly_id)


def list_anomalies(
    session: Session,
    *,
    machine_id: str | None = None,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    review_status: str | None = None,
    only_flagged: bool = False,
) -> list[Anomaly]:
    """List anomalies chronologically with optional filters."""
    stmt = select(Anomaly).order_by(Anomaly.timestamp.asc(), Anomaly.id.asc())
    if machine_id is not None:
        stmt = stmt.where(Anomaly.machine_id == machine_id)
    if start_ts is not None:
        stmt = stmt.where(Anomaly.timestamp >= start_ts)
    if end_ts is not None:
        stmt = stmt.where(Anomaly.timestamp <= end_ts)
    if review_status is not None:
        stmt = stmt.where(Anomaly.review_status == review_status)
    if only_flagged:
        stmt = stmt.where(Anomaly.is_anomaly.is_(True))
    return list(session.scalars(stmt).all())


def update_anomaly_review(
    session: Session,
    anomaly_id: int,
    *,
    review_status: str,
    reviewer_notes: str | None = None,
) -> Anomaly:
    """Update investigator review status and notes on an anomaly."""
    anomaly = get_anomaly(session, anomaly_id)
    if anomaly is None:
        raise RecordNotFoundError(f"Anomaly #{anomaly_id} not found.")
    anomaly.review_status = review_status
    if reviewer_notes is not None:
        anomaly.reviewer_notes = reviewer_notes
    _commit_or_rollback(session, f"update anomaly #{anomaly_id}")
    session.refresh(anomaly)
    return anomaly


# ---------------------------------------------------------------------------
# Investigations, Evidence, Maintenance, and Reports
# ---------------------------------------------------------------------------
def create_investigation(
    session: Session,
    *,
    machine_id: str,
    title: str,
    incident_start: datetime,
    incident_end: datetime,
    status: str = "open",
    observed_symptoms: str | None = None,
    notes: str | None = None,
) -> Investigation:
    """Create a failure investigation case."""
    inv = Investigation(
        machine_id=machine_id,
        title=title.strip(),
        incident_start=incident_start,
        incident_end=incident_end,
        status=status,
        observed_symptoms=observed_symptoms,
        notes=notes,
    )
    session.add(inv)
    _commit_or_rollback(session, f"create investigation '{title}'")
    session.refresh(inv)
    return inv


def get_investigation(
    session: Session, investigation_id: int
) -> Investigation | None:
    """Retrieve an investigation case by ID."""
    return session.get(Investigation, investigation_id)


def list_investigations(
    session: Session,
    *,
    machine_id: str | None = None,
    status: str | None = None,
) -> list[Investigation]:
    """List investigations newest first."""
    stmt = select(Investigation).order_by(
        Investigation.created_at.desc(), Investigation.id.desc()
    )
    if machine_id is not None:
        stmt = stmt.where(Investigation.machine_id == machine_id)
    if status is not None:
        stmt = stmt.where(Investigation.status == status)
    return list(session.scalars(stmt).all())


def update_investigation(
    session: Session, investigation_id: int, **fields: Any
) -> Investigation:
    """Update fields and audit timestamp on an existing investigation."""
    inv = get_investigation(session, investigation_id)
    if inv is None:
        raise RecordNotFoundError(f"Investigation #{investigation_id} not found.")
    allowed = {
        "title",
        "incident_start",
        "incident_end",
        "status",
        "observed_symptoms",
        "notes",
        "reviewed_by",
        "reviewed_at",
    }
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported investigation field: '{key}'")
        setattr(inv, key, value)
    inv.updated_at = utc_now()
    _commit_or_rollback(session, f"update investigation #{investigation_id}")
    session.refresh(inv)
    return inv


def delete_investigation(session: Session, investigation_id: int) -> None:
    """Delete an investigation case and its cascaded evidence/reports."""
    inv = get_investigation(session, investigation_id)
    if inv is None:
        raise RecordNotFoundError(f"Investigation #{investigation_id} not found.")
    session.delete(inv)
    _commit_or_rollback(session, f"delete investigation #{investigation_id}")


def add_investigation_evidence(
    session: Session,
    *,
    investigation_id: int,
    evidence_type: str,
    description: str,
    stance: str = "supporting",
    reading_id: int | None = None,
    anomaly_id: int | None = None,
    created_by: str = "system",
) -> InvestigationEvidence:
    """Attach a structured evidence item to an investigation."""
    item = InvestigationEvidence(
        investigation_id=investigation_id,
        evidence_type=evidence_type,
        description=description,
        stance=stance,
        reading_id=reading_id,
        anomaly_id=anomaly_id,
        created_by=created_by,
    )
    session.add(item)
    _commit_or_rollback(session, f"add evidence to investigation #{investigation_id}")
    session.refresh(item)
    return item


def list_investigation_evidence(
    session: Session, investigation_id: int
) -> list[InvestigationEvidence]:
    """List evidence items for an investigation chronologically."""
    stmt = (
        select(InvestigationEvidence)
        .where(InvestigationEvidence.investigation_id == investigation_id)
        .order_by(InvestigationEvidence.created_at.asc(), InvestigationEvidence.id.asc())
    )
    return list(session.scalars(stmt).all())


def delete_investigation_evidence(
    session: Session, evidence_id: int
) -> None:
    """Delete a single evidence item by ID."""
    item = session.get(InvestigationEvidence, evidence_id)
    if item is None:
        raise RecordNotFoundError(f"Evidence #{evidence_id} not found.")
    session.delete(item)
    _commit_or_rollback(session, f"delete evidence #{evidence_id}")


def update_investigation_evidence(
    session: Session,
    evidence_id: int,
    *,
    description: str,
    stance: str | None = None,
    created_by: str | None = None,
) -> InvestigationEvidence:
    """Update an existing investigation evidence / timeline entry."""
    item = session.get(InvestigationEvidence, evidence_id)
    if item is None:
        raise RecordNotFoundError(f"Evidence #{evidence_id} not found.")
    item.description = description
    if stance is not None:
        item.stance = stance
    if created_by is not None:
        item.created_by = created_by
    _commit_or_rollback(session, f"update evidence #{evidence_id}")
    session.refresh(item)
    return item


def create_maintenance_record(
    session: Session,
    *,
    machine_id: str,
    event_date: datetime,
    action: str,
    notes: str | None = None,
    downtime_minutes: float = 0.0,
) -> MaintenanceRecord:
    """Record a maintenance or recovery event for a machine."""
    rec = MaintenanceRecord(
        machine_id=machine_id,
        event_date=event_date,
        action=action,
        notes=notes,
        downtime_minutes=downtime_minutes,
    )
    session.add(rec)
    _commit_or_rollback(session, f"create maintenance record for '{machine_id}'")
    session.refresh(rec)
    return rec


def list_maintenance_records(
    session: Session,
    *,
    machine_id: str | None = None,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
) -> list[MaintenanceRecord]:
    """List maintenance records chronologically."""
    stmt = select(MaintenanceRecord).order_by(MaintenanceRecord.event_date.asc())
    if machine_id is not None:
        stmt = stmt.where(MaintenanceRecord.machine_id == machine_id)
    if start_ts is not None:
        stmt = stmt.where(MaintenanceRecord.event_date >= start_ts)
    if end_ts is not None:
        stmt = stmt.where(MaintenanceRecord.event_date <= end_ts)
    return list(session.scalars(stmt).all())


def create_generated_report(
    session: Session,
    *,
    investigation_id: int,
    report_type: str,
    file_path: str,
    report_version: str = "1.0",
) -> GeneratedReport:
    """Persist metadata for a generated PDF or CSV report."""
    rep = GeneratedReport(
        investigation_id=investigation_id,
        report_type=report_type,
        file_path=file_path,
        report_version=report_version,
    )
    session.add(rep)
    _commit_or_rollback(session, f"create report metadata for #{investigation_id}")
    session.refresh(rep)
    return rep


def list_generated_reports(
    session: Session, *, investigation_id: int | None = None
) -> list[GeneratedReport]:
    """List generated reports newest first."""
    stmt = select(GeneratedReport).order_by(
        GeneratedReport.generated_at.desc(), GeneratedReport.id.desc()
    )
    if investigation_id is not None:
        stmt = stmt.where(GeneratedReport.investigation_id == investigation_id)
    return list(session.scalars(stmt).all())


# ---------------------------------------------------------------------------
# Maintenance Recommendations
# ---------------------------------------------------------------------------
def create_recommendation(
    session: Session,
    *,
    machine_id: str,
    rule_code: str,
    detected_symptom: str,
    priority: str,
    evidence_strength: str,
    evidence_score: float,
    possible_causes: list[str],
    inspection_steps: list[str],
    suggested_action: str,
    supporting_evidence: list[str],
    safety_notice: str,
    investigation_id: int | None = None,
    anomaly_id: int | None = None,
    confirmation_status: str = "pending_review",
) -> MaintenanceRecommendation:
    """Persist a corrective action recommendation record."""
    rec = MaintenanceRecommendation(
        machine_id=machine_id,
        investigation_id=investigation_id,
        anomaly_id=anomaly_id,
        rule_code=rule_code,
        detected_symptom=detected_symptom,
        priority=priority,
        evidence_strength=evidence_strength,
        evidence_score=evidence_score,
        possible_causes_json=possible_causes,
        inspection_steps_json=inspection_steps,
        suggested_action=suggested_action,
        supporting_evidence_json=supporting_evidence,
        safety_notice=safety_notice,
        confirmation_status=confirmation_status,
    )
    session.add(rec)
    _commit_or_rollback(session, f"create recommendation '{rule_code}' for '{machine_id}'")
    session.refresh(rec)
    return rec


def get_recommendation(
    session: Session, recommendation_id: int
) -> MaintenanceRecommendation | None:
    """Retrieve a maintenance recommendation by primary key."""
    return session.get(MaintenanceRecommendation, recommendation_id)


def find_pending_recommendation(
    session: Session,
    *,
    machine_id: str,
    rule_code: str,
) -> MaintenanceRecommendation | None:
    """Find an open/pending_review recommendation matching machine_id and rule_code."""
    stmt = (
        select(MaintenanceRecommendation)
        .where(
            MaintenanceRecommendation.machine_id == machine_id,
            MaintenanceRecommendation.rule_code == rule_code,
            MaintenanceRecommendation.confirmation_status == "pending_review",
        )
        .order_by(MaintenanceRecommendation.id.desc())
    )
    return session.scalar(stmt)


def list_recommendations(
    session: Session,
    *,
    machine_id: str | None = None,
    priority: str | None = None,
    confirmation_status: str | None = None,
) -> list[MaintenanceRecommendation]:
    """List persisted recommendations newest first with optional filters."""
    stmt = select(MaintenanceRecommendation).order_by(
        MaintenanceRecommendation.updated_at.desc(),
        MaintenanceRecommendation.id.desc(),
    )
    if machine_id is not None:
        stmt = stmt.where(MaintenanceRecommendation.machine_id == machine_id)
    if priority is not None:
        stmt = stmt.where(MaintenanceRecommendation.priority == priority)
    if confirmation_status is not None:
        stmt = stmt.where(
            MaintenanceRecommendation.confirmation_status == confirmation_status
        )
    return list(session.scalars(stmt).all())


def update_recommendation(
    session: Session,
    recommendation_id: int,
    **fields: Any,
) -> MaintenanceRecommendation:
    """Update confirmation or telemetry evidence fields on a recommendation."""
    rec = get_recommendation(session, recommendation_id)
    if rec is None:
        raise RecordNotFoundError(f"Recommendation #{recommendation_id} not found.")
    allowed = {
        "detected_symptom",
        "priority",
        "evidence_strength",
        "evidence_score",
        "possible_causes_json",
        "inspection_steps_json",
        "suggested_action",
        "supporting_evidence_json",
        "safety_notice",
        "investigation_id",
        "anomaly_id",
        "confirmation_status",
        "technician_name",
        "technician_notes",
        "confirmed_at",
    }
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported recommendation field: '{key}'")
        setattr(rec, key, value)
    rec.updated_at = utc_now()
    _commit_or_rollback(session, f"update recommendation #{recommendation_id}")
    session.refresh(rec)
    return rec


# ---------------------------------------------------------------------------
# Work Orders, App Users & Audit Logs
# ---------------------------------------------------------------------------
def create_work_order(
    session: Session,
    *,
    machine_id: str,
    title: str,
    description: str | None = None,
    priority: str = "Medium",
    status: str = "Open",
    assigned_to: str | None = None,
    created_by: str = "system",
    investigation_id: int | None = None,
    recommendation_id: int | None = None,
) -> WorkOrder:
    """Persist a new maintenance work order."""
    wo = WorkOrder(
        machine_id=machine_id,
        investigation_id=investigation_id,
        recommendation_id=recommendation_id,
        title=title.strip(),
        description=description,
        priority=priority,
        status=status,
        assigned_to=assigned_to.strip() if assigned_to and assigned_to.strip() else None,
        created_by=created_by.strip() or "system",
    )
    session.add(wo)
    _commit_or_rollback(session, f"create work order '{title}' for '{machine_id}'")
    session.refresh(wo)
    return wo


def get_work_order(session: Session, work_order_id: int) -> WorkOrder | None:
    """Retrieve a work order by primary key."""
    return session.get(WorkOrder, work_order_id)


def list_work_orders(
    session: Session,
    *,
    machine_id: str | None = None,
    status: str | None = None,
    priority: str | None = None,
    assigned_to: str | None = None,
) -> list[WorkOrder]:
    """List work orders newest first with optional filters."""
    stmt = select(WorkOrder).order_by(WorkOrder.updated_at.desc(), WorkOrder.id.desc())
    if machine_id is not None:
        stmt = stmt.where(WorkOrder.machine_id == machine_id)
    if status is not None:
        stmt = stmt.where(WorkOrder.status == status)
    if priority is not None:
        stmt = stmt.where(WorkOrder.priority == priority)
    if assigned_to is not None:
        stmt = stmt.where(WorkOrder.assigned_to == assigned_to)
    return list(session.scalars(stmt).all())


def update_work_order(
    session: Session,
    work_order_id: int,
    **fields: Any,
) -> WorkOrder:
    """Update validated status/assignment/notes fields on an existing work order."""
    wo = get_work_order(session, work_order_id)
    if wo is None:
        raise RecordNotFoundError(f"Work order #{work_order_id} not found.")
    allowed = {
        "title",
        "description",
        "priority",
        "status",
        "assigned_to",
        "inspection_findings",
        "maintenance_actions",
        "completion_notes",
        "verified_by",
        "verified_at",
        "completed_at",
    }
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported work order field: '{key}'")
        setattr(wo, key, value)
    wo.updated_at = utc_now()
    _commit_or_rollback(session, f"update work order #{work_order_id}")
    session.refresh(wo)
    return wo


def create_app_user(
    session: Session,
    *,
    username: str,
    display_name: str,
    role: str,
    password_hash: str,
    active: bool = True,
) -> AppUser:
    """Create a user record storing only salted password hash."""
    user = AppUser(
        username=username.strip().lower(),
        display_name=display_name.strip(),
        role=role.strip().lower(),
        password_hash=password_hash,
        active=active,
    )
    session.add(user)
    _commit_or_rollback(session, f"create user '{username}'")
    session.refresh(user)
    return user


def get_app_user_by_username(session: Session, username: str) -> AppUser | None:
    """Retrieve a user record by normalized lowercase username."""
    stmt = select(AppUser).where(AppUser.username == username.strip().lower())
    return session.scalar(stmt)


def list_app_users(session: Session) -> list[AppUser]:
    """List application users sorted alphabetically."""
    stmt = select(AppUser).order_by(AppUser.username.asc())
    return list(session.scalars(stmt).all())


def update_app_user(session: Session, username: str, **fields: Any) -> AppUser:
    """Update allowed user attributes (role, display_name, active, password_hash)."""
    user = get_app_user_by_username(session, username)
    if user is None:
        raise RecordNotFoundError(f"User '{username}' not found.")
    allowed = {"display_name", "role", "password_hash", "active"}
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported user update field: '{key}'")
        setattr(user, key, value)
    _commit_or_rollback(session, f"update user '{username}'")
    session.refresh(user)
    return user


def create_audit_log(
    session: Session,
    *,
    actor: str,
    role: str,
    action: str,
    entity_type: str,
    entity_id: str | None = None,
    metadata_json: dict[str, Any] | None = None,
) -> AuditLog:
    """Persist an operational audit log entry."""
    entry = AuditLog(
        actor=actor.strip() or "anonymous",
        role=role.strip().lower() or "viewer",
        action=action.strip(),
        entity_type=entity_type.strip(),
        entity_id=str(entity_id) if entity_id is not None else None,
        metadata_json=metadata_json,
    )
    session.add(entry)
    _commit_or_rollback(session, f"record audit log '{action}'")
    session.refresh(entry)
    return entry


def list_audit_logs(
    session: Session,
    *,
    actor: str | None = None,
    action: str | None = None,
    limit: int = 200,
) -> list[AuditLog]:
    """List audit log records newest first."""
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc())
    if actor is not None:
        stmt = stmt.where(AuditLog.actor == actor)
    if action is not None:
        stmt = stmt.where(AuditLog.action == action)
    stmt = stmt.limit(limit)
    return list(session.scalars(stmt).all())
