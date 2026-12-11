"""Module N: Investigation PDF (ReportLab) and CSV report generation service."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.exc import SQLAlchemyError

from src import __version__ as APP_VERSION
from src.config import (
    APP_TITLE,
    CLASSIFIER_UNCERTAIN_THRESHOLD,
    PROTOTYPE_DISCLAIMER,
    REPORTS_DIR,
    SENSOR_COLUMNS,
)
from src.database import repository as repo
from src.database.connection import get_session, init_db
from src.forensics.root_cause import HYPOTHESIS_DISCLAIMER
from src.services.investigation_service import (
    generate_case_hypotheses,
    list_case_evidence,
)
from src.utils.freshness import assess_data_quality


class ReportServiceError(Exception):
    """Raised when report generation or export persistence fails."""


def _to_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


_DEFAULT_HEADER_BG = colors.HexColor("#1f3a5f")


def _table_style(header_bg: colors.Color = _DEFAULT_HEADER_BG) -> TableStyle:
    """Return consistent clean styling for ReportLab summary tables."""
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (0, 0), (-1, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8dc")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )


def _build_hypothesis_chart(hypotheses: list[dict[str, Any]]) -> Drawing | None:
    """Render a native ReportLab bar chart of hypothesis scores (0-100)."""
    if not hypotheses:
        return None
    drawing = Drawing(460, 160)
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 35
    chart.height = 105
    chart.width = 390
    chart.data = [[float(h["score"]) for h in hypotheses]]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.categoryAxis.categoryNames = [h["hypothesis_id"] for h in hypotheses]
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = colors.HexColor("#2b6cb0")
    drawing.add(chart)
    return drawing


def export_investigation_pdf(
    investigation_id: int,
    *,
    reports_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Generate a ReportLab PDF investigation package and log it in generated_reports."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise ReportServiceError(f"Investigation case #{investigation_id} not found.")
            machine = repo.get_machine(session, inv.machine_id)
            start_ts = _to_utc(inv.incident_start)
            end_ts = _to_utc(inv.incident_end)
            readings = repo.list_sensor_readings(
                session, machine_id=inv.machine_id, start_ts=start_ts, end_ts=end_ts
            )
            anomalies = repo.list_anomalies(
                session,
                machine_id=inv.machine_id,
                start_ts=start_ts,
                end_ts=end_ts,
                only_flagged=True,
            )
            evidence_rows = repo.list_investigation_evidence(session, investigation_id)
            model_runs = repo.list_model_runs(session, machine_id=inv.machine_id)
            if not model_runs:
                model_runs = repo.list_model_runs(session)

        readings_df = pd.DataFrame(
            [
                {
                    "timestamp": _to_utc(r.timestamp),
                    "temperature": r.temperature,
                    "vibration": r.vibration,
                    "voltage": r.voltage,
                    "current": r.current,
                    "rpm": r.rpm,
                    "load": r.load,
                    "quality_flag": r.quality_flag,
                }
                for r in readings
            ]
        )
        dq = assess_data_quality(readings_df)
        hyp_payload = generate_case_hypotheses(investigation_id, database_url=database_url)
        hypotheses = hyp_payload["hypotheses"]

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=1.5 * cm,
            rightMargin=1.5 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
            title=f"Investigation Report #{investigation_id}",
        )
        styles = getSampleStyleSheet()
        body = styles["Normal"]
        small = ParagraphStyle("SmallNote", parent=body, fontSize=8, leading=11)
        h1 = styles["Heading1"]
        h2 = styles["Heading2"]

        story: list[Any] = [
            Paragraph(escape(f"{APP_TITLE} — Investigation Report #{inv.id}"), h1),
            Paragraph(
                escape(
                    f"Generated UTC: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')} "
                    f"| App Version: {APP_VERSION}"
                ),
                small,
            ),
            Spacer(1, 6),
            Paragraph(escape(f"LIMITATIONS & SCOPE: {PROTOTYPE_DISCLAIMER}"), small),
            Spacer(1, 10),
        ]

        # 1. Machine & Case Metadata
        story.append(Paragraph("1. Machine & Investigation Case Metadata", h2))
        meta_rows = [
            ["Field", "Value"],
            ["Case ID / Title", f"#{inv.id} — {inv.title}"],
            ["Workflow Status", f"{inv.status} (Reviewed by: {inv.reviewed_by or 'Unreviewed'})"],
            [
                "Machine",
                (
                    f"{machine.machine_id} — {machine.name} ({machine.machine_type}, "
                    f"{machine.location or 'unspecified'})"
                    if machine
                    else inv.machine_id
                ),
            ],
            [
                "Incident Window (UTC)",
                f"{start_ts.strftime('%Y-%m-%d %H:%M')} to {end_ts.strftime('%Y-%m-%d %H:%M')}",
            ],
            ["Observed Symptoms", inv.observed_symptoms or "-"],
            ["Reviewer / Investigator Notes", inv.notes or "-"],
        ]
        meta_table = Table(
            [[Paragraph(escape(str(c)), small) for c in row] for row in meta_rows],
            colWidths=[4.8 * cm, 12.8 * cm],
        )
        meta_table.setStyle(_table_style())
        story.extend([meta_table, Spacer(1, 10)])

        # 2. Data Quality & Sensor Summary
        story.append(Paragraph("2. Telemetry & Data Quality Summary", h2))
        story.append(
            Paragraph(
                escape(
                    f"Rows in window: {dq['total_rows']} | Missingness: {dq['missingness_pct']}% | "
                    f"Duplicate timestamps: {dq['duplicate_timestamp_count']} | "
                    f"Time gaps: {dq['time_gap_count']} | Out-of-order: {dq['out_of_order_count']}"
                ),
                body,
            )
        )
        story.append(Spacer(1, 4))
        sensor_rows = [["Sensor", "Min", "Mean", "Max", "Latest"]]
        for s_col in SENSOR_COLUMNS:
            if s_col in readings_df.columns and readings_df[s_col].notna().any():
                vals = pd.to_numeric(readings_df[s_col], errors="coerce").dropna()
                sensor_rows.append(
                    [
                        s_col,
                        f"{vals.min():.2f}",
                        f"{vals.mean():.2f}",
                        f"{vals.max():.2f}",
                        f"{vals.iloc[-1]:.2f}",
                    ]
                )
        if len(sensor_rows) > 1:
            s_tbl = Table(sensor_rows, colWidths=[4.2 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, 3.8 * cm])
            s_tbl.setStyle(_table_style())
            story.append(s_tbl)
        story.append(Spacer(1, 10))

        # 3. Ranked Root-Cause Hypotheses & Chart
        story.append(Paragraph("3. Ranked Root-Cause Hypotheses & Uncertainty", h2))
        story.append(Paragraph(escape(HYPOTHESIS_DISCLAIMER), small))
        story.append(Spacer(1, 4))
        chart = _build_hypothesis_chart(hypotheses)
        if chart is not None:
            story.extend([chart, Spacer(1, 6)])
        hyp_rows = [["Hypothesis", "Score", "Confidence / Uncertainty Status"]]
        for h in hypotheses:
            hyp_rows.append(
                [
                    Paragraph(escape(str(h["title"])), small),
                    Paragraph(f"{h['score']}/100", small),
                    Paragraph(escape(str(h["confidence_band"])), small),
                ]
            )
        h_tbl = Table(hyp_rows, colWidths=[6.8 * cm, 2.4 * cm, 8.4 * cm])
        h_tbl.setStyle(_table_style())
        story.extend([h_tbl, Spacer(1, 10)])

        # 4. Flagged Anomalies & Model Versions
        story.append(Paragraph("4. Anomaly Alerts & Model Provenance", h2))
        model_versions: list[str] = []
        if model_runs:
            m_rows = [["Model Name", "Version", "Seed", "Created UTC"]]
            for mr in model_runs[:6]:
                label = f"{mr.model_name}:{mr.model_version} (seed={mr.random_seed})"
                model_versions.append(label)
                m_rows.append(
                    [
                        mr.model_name,
                        mr.model_version,
                        str(mr.random_seed or "-"),
                        _to_utc(mr.created_at).strftime("%Y-%m-%d %H:%M"),
                    ]
                )
            m_tbl = Table(m_rows, colWidths=[4.8 * cm, 4.4 * cm, 2.6 * cm, 5.8 * cm])
            m_tbl.setStyle(_table_style())
            story.extend([m_tbl, Spacer(1, 6)])
        else:
            story.append(Paragraph("No trained ML model runs recorded yet.", small))
            story.append(Spacer(1, 6))

        story.append(
            Paragraph(
                escape(
                    f"Flagged Isolation Forest anomalies in window: {len(anomalies)} "
                    f"| Classifier uncertainty threshold: {CLASSIFIER_UNCERTAIN_THRESHOLD:.2f}"
                ),
                body,
            )
        )
        if anomalies:
            a_rows = [["ID", "Timestamp UTC", "Score", "Version", "Review Status"]]
            for anom in anomalies[:12]:
                a_rows.append(
                    [
                        f"#{anom.id}",
                        _to_utc(anom.timestamp).strftime("%Y-%m-%d %H:%M"),
                        f"{anom.anomaly_score:.4f}",
                        anom.detector_version,
                        anom.review_status,
                    ]
                )
            a_tbl = Table(a_rows, colWidths=[1.8 * cm, 4.6 * cm, 3.0 * cm, 4.2 * cm, 4.0 * cm])
            a_tbl.setStyle(_table_style())
            story.extend([Spacer(1, 4), a_tbl])
        story.append(Spacer(1, 10))

        # 5. Attached Evidence Items
        story.append(Paragraph(f"5. Attached Evidence Items ({len(evidence_rows)})", h2))
        if evidence_rows:
            e_rows = [["ID", "Type", "Stance", "Description", "Author"]]
            for ev in evidence_rows[:25]:
                e_rows.append(
                    [
                        Paragraph(f"#{ev.id}", small),
                        Paragraph(escape(ev.evidence_type), small),
                        Paragraph(escape(ev.stance), small),
                        Paragraph(escape(ev.description[:220]), small),
                        Paragraph(escape(ev.created_by), small),
                    ]
                )
            e_tbl = Table(
                e_rows, colWidths=[1.4 * cm, 2.8 * cm, 2.4 * cm, 8.6 * cm, 2.4 * cm]
            )
            e_tbl.setStyle(_table_style())
            story.append(e_tbl)
        else:
            story.append(Paragraph("No investigation evidence items attached.", small))

        doc.build(story)
        pdf_bytes = buf.getvalue()

        target_dir = (reports_dir or REPORTS_DIR).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        file_name = f"investigation_{investigation_id}_report_{stamp}.pdf"
        out_path = target_dir / file_name
        out_path.write_bytes(pdf_bytes)

        with get_session(database_url=database_url) as session:
            rep = repo.create_generated_report(
                session,
                investigation_id=investigation_id,
                report_type="pdf",
                file_path=str(out_path),
                report_version=APP_VERSION,
            )

        return {
            "report_id": rep.id,
            "investigation_id": investigation_id,
            "report_type": "pdf",
            "file_name": file_name,
            "file_path": str(out_path),
            "pdf_bytes": pdf_bytes,
            "model_versions": model_versions,
            "data_quality": dq,
            "evidence_count": len(evidence_rows),
        }
    except ReportServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise ReportServiceError(f"PDF report generation failed: {exc}") from exc


def export_evidence_csv(
    investigation_id: int,
    *,
    reports_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Export investigation case evidence items as UTF-8 CSV and record in DB."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            inv = repo.get_investigation(session, investigation_id)
            if inv is None:
                raise ReportServiceError(f"Investigation case #{investigation_id} not found.")
        rows = list_case_evidence(investigation_id, database_url=database_url)

        records = [
            {
                "evidence_id": e["id"],
                "investigation_id": e["investigation_id"],
                "evidence_type": e["evidence_type"],
                "stance": e["stance"],
                "reading_id": e["reading_id"],
                "anomaly_id": e["anomaly_id"],
                "source_timestamp": e["source_timestamp"],
                "description": e["description"],
                "created_by": e["created_by"],
                "created_at": _to_utc(e["created_at"]).isoformat(),
            }
            for e in rows
        ]
        cols = [
            "evidence_id",
            "investigation_id",
            "evidence_type",
            "stance",
            "reading_id",
            "anomaly_id",
            "source_timestamp",
            "description",
            "created_by",
            "created_at",
        ]
        df = pd.DataFrame(records, columns=cols)
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        target_dir = (reports_dir or REPORTS_DIR).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        file_name = f"investigation_{investigation_id}_evidence_{stamp}.csv"
        out_path = target_dir / file_name
        out_path.write_bytes(csv_bytes)

        with get_session(database_url=database_url) as session:
            rep = repo.create_generated_report(
                session,
                investigation_id=investigation_id,
                report_type="csv",
                file_path=str(out_path),
                report_version=APP_VERSION,
            )

        return {
            "report_id": rep.id,
            "investigation_id": investigation_id,
            "report_type": "csv",
            "file_name": file_name,
            "file_path": str(out_path),
            "csv_bytes": csv_bytes,
            "row_count": len(records),
        }
    except ReportServiceError:
        raise
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise ReportServiceError(f"CSV evidence export failed: {exc}") from exc


def list_case_reports(
    investigation_id: int | None = None,
    *,
    database_url: str | None = None,
) -> list[dict[str, Any]]:
    """List persisted generated reports newest first."""
    try:
        init_db(database_url=database_url)
        with get_session(database_url=database_url) as session:
            rows = repo.list_generated_reports(session, investigation_id=investigation_id)
            return [
                {
                    "id": r.id,
                    "investigation_id": r.investigation_id,
                    "report_type": r.report_type,
                    "file_path": r.file_path,
                    "report_version": r.report_version,
                    "generated_at": _to_utc(r.generated_at),
                }
                for r in rows
            ]
    except (SQLAlchemyError, repo.RepositoryError, OSError, ValueError) as exc:
        raise ReportServiceError(f"Failed to load generated reports: {exc}") from exc


__all__ = [
    "ReportServiceError",
    "export_evidence_csv",
    "export_investigation_pdf",
    "list_case_reports",
]
