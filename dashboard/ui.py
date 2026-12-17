"""Shared Streamlit industrial SaaS design system, badges, and Plotly theme helpers."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from src.config import PROTOTYPE_DISCLAIMER

INDUSTRIAL_PALETTE: dict[str, str] = {
    "navy": "#0F4C81",
    "slate": "#334155",
    "ink": "#0F172A",
    "muted": "#475569",
    "surface": "#FFFFFF",
    "surface_alt": "#F8FAFC",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
}

INDUSTRIAL_CHART_COLORS: tuple[str, ...] = (
    "#0F4C81",
    "#0D9488",
    "#D97706",
    "#DC2626",
    "#475569",
    "#2563EB",
)

STATUS_STYLE_MAP: dict[str, dict[str, str]] = {
    "healthy": {
        "label": "Healthy",
        "tone": "healthy",
        "fg": "#166534",
        "bg": "#DCFCE7",
        "border": "#86EFAC",
        "accent": "#15803D",
    },
    "confirmed": {
        "label": "Confirmed Failure",
        "tone": "critical",
        "fg": "#991B1B",
        "bg": "#FEE2E2",
        "border": "#FCA5A5",
        "accent": "#B91C1C",
    },
    "warning": {
        "label": "Warning",
        "tone": "warning",
        "fg": "#92400E",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "accent": "#B45309",
    },
    "moderate": {
        "label": "Moderate",
        "tone": "warning",
        "fg": "#92400E",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "accent": "#B45309",
    },
    "unreviewed": {
        "label": "Unreviewed Prediction",
        "tone": "warning",
        "fg": "#92400E",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "accent": "#B45309",
    },
    "critical": {
        "label": "Critical",
        "tone": "critical",
        "fg": "#991B1B",
        "bg": "#FEE2E2",
        "border": "#FCA5A5",
        "accent": "#B91C1C",
    },
    "high": {
        "label": "High",
        "tone": "critical",
        "fg": "#991B1B",
        "bg": "#FEE2E2",
        "border": "#FCA5A5",
        "accent": "#B91C1C",
    },
    "low": {
        "label": "Low",
        "tone": "info",
        "fg": "#1E40AF",
        "bg": "#DBEAFE",
        "border": "#93C5FD",
        "accent": "#1D4ED8",
    },
    "false_positive": {
        "label": "False Positive",
        "tone": "neutral",
        "fg": "#334155",
        "bg": "#F1F5F9",
        "border": "#CBD5E1",
        "accent": "#475569",
    },
    "live": {
        "label": "LIVE",
        "tone": "healthy",
        "fg": "#166534",
        "bg": "#DCFCE7",
        "border": "#86EFAC",
        "accent": "#15803D",
    },
    "recent": {
        "label": "RECENT",
        "tone": "info",
        "fg": "#1E40AF",
        "bg": "#DBEAFE",
        "border": "#93C5FD",
        "accent": "#1D4ED8",
    },
    "stale": {
        "label": "STALE",
        "tone": "warning",
        "fg": "#92400E",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "accent": "#B45309",
    },
    "synthetic": {
        "label": "SYNTHETIC DEMO",
        "tone": "warning",
        "fg": "#92400E",
        "bg": "#FEF3C7",
        "border": "#FCD34D",
        "accent": "#B45309",
    },
    "public benchmark": {
        "label": "PUBLIC BENCHMARK (CC BY 4.0)",
        "tone": "info",
        "fg": "#1E40AF",
        "bg": "#DBEAFE",
        "border": "#93C5FD",
        "accent": "#1D4ED8",
    },
    "nasa benchmark": {
        "label": "PUBLIC BENCHMARK (NASA PCoE)",
        "tone": "info",
        "fg": "#1E40AF",
        "bg": "#DBEAFE",
        "border": "#93C5FD",
        "accent": "#1D4ED8",
    },
    "uploaded csv": {
        "label": "UPLOADED CSV",
        "tone": "healthy",
        "fg": "#166534",
        "bg": "#DCFCE7",
        "border": "#86EFAC",
        "accent": "#15803D",
    },
    "no data": {
        "label": "No Data",
        "tone": "neutral",
        "fg": "#475569",
        "bg": "#F1F5F9",
        "border": "#CBD5E1",
        "accent": "#64748B",
    },
    "neutral": {
        "label": "Neutral",
        "tone": "neutral",
        "fg": "#1E293B",
        "bg": "#F8FAFC",
        "border": "#CBD5E1",
        "accent": "#0F4C81",
    },
}

_INDUSTRIAL_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid #CBD5E1;
    }
    .iff-kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left-width: 4px;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.5rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .iff-kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    .iff-kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.2;
        color: #0F172A;
    }
    .iff-kpi-delta {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .iff-badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        border: 1px solid transparent;
        font-size: 0.75rem;
        font-weight: 600;
        line-height: 1.3;
        vertical-align: middle;
        margin-right: 0.35rem;
    }
    .iff-section-header {
        margin-top: 0.9rem;
        margin-bottom: 0.35rem;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .iff-section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    .iff-section-sub {
        font-size: 0.85rem;
        color: #475569;
        margin-top: 0.15rem;
    }
</style>
"""


def get_status_style(status: str | None) -> dict[str, str]:
    """Return consistent color/badge metadata for a health, severity, or freshness label."""
    if not status or not status.strip():
        return dict(STATUS_STYLE_MAP["no data"])
    normalized = status.strip().lower().replace("_", " ")
    if normalized in STATUS_STYLE_MAP:
        return dict(STATUS_STYLE_MAP[normalized])
    snake = status.strip().lower().replace(" ", "_")
    if snake in STATUS_STYLE_MAP:
        return dict(STATUS_STYLE_MAP[snake])
    return dict(STATUS_STYLE_MAP["neutral"], label=status.strip())


def apply_industrial_theme() -> None:
    """Inject restrained industrial SaaS layout and typography styles."""
    st.markdown(_INDUSTRIAL_CSS, unsafe_allow_html=True)


def format_status_badge_html(status: str | None, *, prefix: str | None = None) -> str:
    """Build accessible inline HTML pill markup for status badges."""
    style = get_status_style(status)
    text = f"{prefix}: {style['label']}" if prefix else style["label"]
    safe_text = html.escape(text)
    return (
        f"<span class='iff-badge' style='color:{style['fg']};"
        f"background-color:{style['bg']};border-color:{style['border']};'>"
        f"{safe_text}</span>"
    )


def build_kpi_card_html(
    label: str,
    value: Any,
    *,
    delta: str | None = None,
    tone: str = "neutral",
    help_text: str | None = None,
) -> str:
    """Return high-contrast HTML markup for a single KPI metric card."""
    style = get_status_style(tone)
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    title_attr = f" title='{html.escape(help_text)}'" if help_text else ""
    delta_html = (
        f"<div class='iff-kpi-delta'>{html.escape(delta)}</div>" if delta else ""
    )
    return (
        f"<div class='iff-kpi-card' style='border-left-color:{style['accent']};'{title_attr}>"
        f"<div class='iff-kpi-label'>{safe_label}</div>"
        f"<div class='iff-kpi-value'>{safe_value}</div>"
        f"{delta_html}"
        "</div>"
    )


def render_kpi_card(
    label: str,
    value: Any,
    *,
    delta: str | None = None,
    tone: str = "neutral",
    help_text: str | None = None,
) -> None:
    """Render a styled KPI card inside the active Streamlit container."""
    st.markdown(
        build_kpi_card_html(
            label,
            value,
            delta=delta,
            tone=tone,
            help_text=help_text,
        ),
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str | None = None) -> None:
    """Render a standardized section heading with subtle bottom rule and subtitle."""
    safe_title = html.escape(title)
    sub_html = (
        f"<div class='iff-section-sub'>{html.escape(subtitle)}</div>"
        if subtitle
        else ""
    )
    st.markdown(
        f"<div class='iff-section-header'>"
        f"<div class='iff-section-title'>{safe_title}</div>"
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def render_status_badges_bar(
    *,
    freshness_status: str | None = None,
    contains_synthetic: bool = False,
    health_status: str | None = None,
) -> None:
    """Render a compact horizontal row of status badges for freshness/demo/health."""
    pills: list[str] = []
    if health_status:
        pills.append(format_status_badge_html(health_status, prefix="Health"))
    if freshness_status:
        pills.append(format_status_badge_html(freshness_status, prefix="Data"))
    if contains_synthetic:
        pills.append(format_status_badge_html("synthetic"))
    if pills:
        st.markdown("".join(pills), unsafe_allow_html=True)


def render_app_header(title: str, subtitle: str) -> None:
    """Render standardized page heading, industrial styling, and prototype safety disclaimer."""
    apply_industrial_theme()
    st.title(title)
    st.caption(subtitle)
    st.info(PROTOTYPE_DISCLAIMER)


def render_synthetic_data_banner(contains_synthetic: bool) -> None:
    """Display an explicit warning whenever synthetic demo data is present."""
    if contains_synthetic:
        st.warning(
            "**SYNTHETIC DEMO DATA ACTIVE:** Sample records are computer-generated "
            "for educational/portfolio demonstration (`source_label='synthetic_demo'`) "
            "and do not prove real-world industrial performance."
        )


def render_freshness_badge(freshness_status: str) -> str:
    """Format a clear textual label for dataset freshness."""
    labels = {
        "LIVE": "LIVE (<= 15 min old)",
        "RECENT": "RECENT (<= 24 hr old)",
        "STALE": "STALE (> 24 hr old / historical)",
        "NO DATA": "NO DATA",
    }
    return labels.get(freshness_status, freshness_status)


def render_empty_state(
    message: str,
    *,
    title: str | None = None,
    suggestion: str | None = None,
) -> None:
    """Render a consistent empty-state notice using native Streamlit controls."""
    text = f"**{title}:** {message}" if title else message
    if suggestion:
        text = f"{text}\n\nNext step: {suggestion}"
    st.info(text)


def render_error_state(
    message: str,
    *,
    title: str | None = "Operation Failed",
) -> None:
    """Render a clean, readable error callout without leaking raw tracebacks."""
    text = f"**{title}:** {message}" if title else message
    st.error(text)


def apply_industrial_chart_style(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 340,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    hovermode: str = "x unified",
    show_legend: bool = True,
) -> go.Figure:
    """Apply clean industrial SaaS typography, gridlines, and spacing to a Plotly figure."""
    layout_updates: dict[str, Any] = {
        "template": "plotly_white",
        "height": height,
        "paper_bgcolor": INDUSTRIAL_PALETTE["surface"],
        "plot_bgcolor": INDUSTRIAL_PALETTE["surface"],
        "font": {"family": "sans-serif", "size": 12, "color": INDUSTRIAL_PALETTE["ink"]},
        "colorway": list(INDUSTRIAL_CHART_COLORS),
        "hovermode": hovermode,
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        "margin": {"l": 48, "r": 24, "t": 56, "b": 44},
    }
    if title is not None:
        layout_updates["title"] = {
            "text": title,
            "font": {"size": 15, "color": INDUSTRIAL_PALETTE["ink"]},
            "x": 0.01,
        }
    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        showgrid=True,
        gridcolor=INDUSTRIAL_PALETTE["grid"],
        linecolor=INDUSTRIAL_PALETTE["border"],
        title_text=xaxis_title if xaxis_title is not None else fig.layout.xaxis.title.text,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=INDUSTRIAL_PALETTE["grid"],
        linecolor=INDUSTRIAL_PALETTE["border"],
        title_text=yaxis_title if yaxis_title is not None else fig.layout.yaxis.title.text,
    )
    return fig
