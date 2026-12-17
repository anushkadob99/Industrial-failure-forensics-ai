"""SQLAlchemy 2.x ORM models for Industrial Failure Forensics AI (9 tables)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base declarative class for all ORM tables."""


class Machine(Base):
    """Registered industrial machine metadata and illustrative sensor config."""

    __tablename__ = "machines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    machine_type: Mapped[str] = mapped_column(String(80), nullable=False)
    location: Mapped[str | None] = mapped_column(String(120), nullable=True)
    installation_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    sensor_config_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    readings: Mapped[list[SensorReading]] = relationship(back_populates="machine")
    anomalies: Mapped[list[Anomaly]] = relationship(back_populates="machine")
    investigations: Mapped[list[Investigation]] = relationship(back_populates="machine")
    maintenance_records: Mapped[list[MaintenanceRecord]] = relationship(
        back_populates="machine"
    )
    model_runs: Mapped[list[ModelRun]] = relationship(back_populates="machine")
    recommendations: Mapped[list[MaintenanceRecommendation]] = relationship(
        back_populates="machine"
    )
    work_orders: Mapped[list[WorkOrder]] = relationship(back_populates="machine")


class DataImport(Base):
    """Audit record for each synthetic seed or CSV file ingestion."""

    __tablename__ = "data_imports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    imported_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    total_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    accepted_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    flagged_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    rejected_rows: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    source_label: Mapped[str] = mapped_column(String(50), nullable=False)
    checksum: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )

    readings: Mapped[list[SensorReading]] = relationship(back_populates="data_import")


class SensorReading(Base):
    """Time-series sensor observations linked to a machine and import batch."""

    __tablename__ = "sensor_readings"
    __table_args__ = (
        UniqueConstraint(
            "machine_id",
            "device_channel",
            "timestamp",
            name="uq_reading_machine_channel_ts",
        ),
        Index("ix_sensor_readings_machine_ts", "machine_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    import_id: Mapped[int] = mapped_column(
        ForeignKey("data_imports.id", ondelete="CASCADE"), index=True, nullable=False
    )
    device_channel: Mapped[str] = mapped_column(
        String(64), default="default", nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    vibration: Mapped[float | None] = mapped_column(Float, nullable=True)
    voltage: Mapped[float | None] = mapped_column(Float, nullable=True)
    current: Mapped[float | None] = mapped_column(Float, nullable=True)
    rpm: Mapped[float | None] = mapped_column(Float, nullable=True)
    load: Mapped[float | None] = mapped_column(Float, nullable=True)
    failure_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_imputed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    quality_flag: Mapped[str] = mapped_column(
        String(32), default="ok", nullable=False
    )
    quality_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    machine: Mapped[Machine] = relationship(back_populates="readings")
    data_import: Mapped[DataImport] = relationship(back_populates="readings")
    anomalies: Mapped[list[Anomaly]] = relationship(back_populates="reading")


class ModelRun(Base):
    """Metadata and metrics for trained/evaluated ML model executions."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str | None] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    random_seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    train_start: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    train_end: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    feature_schema_json: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    machine: Mapped[Machine | None] = relationship(back_populates="model_runs")
    anomalies: Mapped[list[Anomaly]] = relationship(back_populates="model_run")


class Anomaly(Base):
    """Detected anomaly scores and human review status linked to readings."""

    __tablename__ = "anomalies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    reading_id: Mapped[int] = mapped_column(
        ForeignKey("sensor_readings.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_runs.id", ondelete="SET NULL"), index=True, nullable=True
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    threshold_used: Mapped[float | None] = mapped_column(Float, nullable=True)
    detector_version: Mapped[str] = mapped_column(String(64), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    review_status: Mapped[str] = mapped_column(
        String(32), default="unreviewed", nullable=False
    )
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    machine: Mapped[Machine] = relationship(back_populates="anomalies")
    reading: Mapped[SensorReading] = relationship(back_populates="anomalies")
    model_run: Mapped[ModelRun | None] = relationship(back_populates="anomalies")


class Investigation(Base):
    """Post-event failure investigation case record."""

    __tablename__ = "investigations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    incident_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    incident_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)
    observed_symptoms: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
    reviewed_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    machine: Mapped[Machine] = relationship(back_populates="investigations")
    evidence_items: Mapped[list[InvestigationEvidence]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )
    reports: Mapped[list[GeneratedReport]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan"
    )


class InvestigationEvidence(Base):
    """Structured evidence item linked to an investigation case."""

    __tablename__ = "investigation_evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    evidence_type: Mapped[str] = mapped_column(String(40), nullable=False)
    reading_id: Mapped[int | None] = mapped_column(
        ForeignKey("sensor_readings.id", ondelete="SET NULL"), nullable=True
    )
    anomaly_id: Mapped[int | None] = mapped_column(
        ForeignKey("anomalies.id", ondelete="SET NULL"), nullable=True
    )
    stance: Mapped[str] = mapped_column(
        String(32), default="supporting", nullable=False
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(
        String(100), default="system", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    investigation: Mapped[Investigation] = relationship(back_populates="evidence_items")


class MaintenanceRecord(Base):
    """Recorded maintenance/recovery event for timeline reconstruction."""

    __tablename__ = "maintenance_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    event_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    action: Mapped[str] = mapped_column(String(150), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    downtime_minutes: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    machine: Mapped[Machine] = relationship(back_populates="maintenance_records")


class GeneratedReport(Base):
    """Metadata for exported PDF and CSV investigation reports."""

    __tablename__ = "generated_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    investigation_id: Mapped[int] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    report_type: Mapped[str] = mapped_column(String(20), nullable=False)
    file_path: Mapped[str] = mapped_column(String(255), nullable=False)
    report_version: Mapped[str] = mapped_column(
        String(32), default="1.0", nullable=False
    )
    generated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    investigation: Mapped[Investigation] = relationship(back_populates="reports")


class MaintenanceRecommendation(Base):
    """Rule-based advisory corrective action recommendation with technician verification."""

    __tablename__ = "maintenance_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    investigation_id: Mapped[int | None] = mapped_column(
        ForeignKey("investigations.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    anomaly_id: Mapped[int | None] = mapped_column(
        ForeignKey("anomalies.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    rule_code: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    detected_symptom: Mapped[str] = mapped_column(String(200), nullable=False)
    priority: Mapped[str] = mapped_column(String(24), default="Medium", nullable=False)
    evidence_strength: Mapped[str] = mapped_column(
        String(32), default="Moderate", nullable=False
    )
    evidence_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    possible_causes_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    inspection_steps_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    suggested_action: Mapped[str] = mapped_column(Text, nullable=False)
    supporting_evidence_json: Mapped[list[str] | None] = mapped_column(
        JSON, nullable=True
    )
    safety_notice: Mapped[str] = mapped_column(Text, nullable=False)
    confirmation_status: Mapped[str] = mapped_column(
        String(32), default="pending_review", index=True, nullable=False
    )
    technician_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    technician_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    machine: Mapped[Machine] = relationship(back_populates="recommendations")


class WorkOrder(Base):
    """Maintenance task / work order linked to machines, investigations, and recommendations."""

    __tablename__ = "work_orders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(
        ForeignKey("machines.machine_id", onupdate="CASCADE", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    investigation_id: Mapped[int | None] = mapped_column(
        ForeignKey("investigations.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    recommendation_id: Mapped[int | None] = mapped_column(
        ForeignKey("maintenance_recommendations.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    priority: Mapped[str] = mapped_column(String(24), default="Medium", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="Open", index=True, nullable=False)
    assigned_to: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_by: Mapped[str] = mapped_column(String(100), default="system", nullable=False)
    inspection_findings: Mapped[str | None] = mapped_column(Text, nullable=True)
    maintenance_actions: Mapped[str | None] = mapped_column(Text, nullable=True)
    completion_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    verified_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    verified_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    machine: Mapped[Machine] = relationship(back_populates="work_orders")


class AppUser(Base):
    """Application user account with salted PBKDF2 password hash and RBAC role."""

    __tablename__ = "app_users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="viewer", nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class AuditLog(Base):
    """Tamper-evident operation audit trail excluding passwords, tokens, and secrets."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )
