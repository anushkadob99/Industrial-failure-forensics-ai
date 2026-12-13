"""Focused tests for Phase 3 shared industrial SaaS UI helpers and Plotly theme."""

from __future__ import annotations

import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from dashboard.ui import (
    INDUSTRIAL_CHART_COLORS,
    apply_industrial_chart_style,
    build_kpi_card_html,
    format_status_badge_html,
    get_status_style,
    render_freshness_badge,
)


def test_status_style_mapping_covers_health_severity_and_fallback() -> None:
    """Status style lookup maps health, review, freshness, and safe unknown fallbacks."""
    healthy = get_status_style("Healthy")
    warning = get_status_style("Warning")
    critical = get_status_style("Critical")
    no_data = get_status_style(None)
    confirmed = get_status_style("confirmed")
    false_pos = get_status_style("false_positive")
    custom = get_status_style("Custom Status")

    assert healthy["tone"] == "healthy"
    assert warning["tone"] == "warning"
    assert critical["tone"] == "critical"
    assert healthy["accent"] != warning["accent"] != critical["accent"]
    assert no_data["label"] == "No Data"
    assert confirmed["label"] == "Confirmed Failure"
    assert false_pos["label"] == "False Positive"
    assert custom["label"] == "Custom Status"


def test_kpi_card_and_badge_html_escape_inputs() -> None:
    """KPI card and badge helpers render escaped labels, values, and deltas."""
    card = build_kpi_card_html(
        "Critical <Machines>",
        3,
        delta="+1 today",
        tone="critical",
        help_text="Tooltip <safe>",
    )
    assert "Critical &lt;Machines&gt;" in card
    assert ">3<" in card
    assert "+1 today" in card
    assert "Tooltip &lt;safe&gt;" in card

    badge = format_status_badge_html("Warning", prefix="Health")
    assert "Health: Warning" in badge
    assert "iff-badge" in badge


def test_apply_industrial_chart_style_configures_plotly_figure() -> None:
    """Plotly chart styling helper sets white template, axes, height, and palette."""
    fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[40.0, 42.5, 45.0])])
    styled = apply_industrial_chart_style(
        fig,
        title="M-101 Temperature",
        height=380,
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Temperature (°C)",
    )
    assert styled is fig
    assert styled.layout.height == 380
    assert styled.layout.title.text == "M-101 Temperature"
    assert styled.layout.xaxis.title.text == "Timestamp (UTC)"
    assert styled.layout.yaxis.title.text == "Temperature (°C)"
    assert styled.layout.hovermode == "x unified"
    assert tuple(styled.layout.colorway) == INDUSTRIAL_CHART_COLORS


def test_empty_and_error_state_helpers_render_in_streamlit() -> None:
    """Empty/error helpers, KPI cards, and section headers render cleanly in AppTest."""
    script = """
from dashboard.ui import (
    render_app_header,
    render_empty_state,
    render_error_state,
    render_kpi_card,
    render_section_heading,
    render_status_badges_bar,
)

render_app_header("Test Header", "Test Subtitle")
render_status_badges_bar(freshness_status="RECENT", contains_synthetic=True, health_status="Healthy")
render_kpi_card("Active Machines", 4, delta="All monitored", tone="healthy")
render_section_heading("Empty Preview", "Checks empty and error callouts")
render_empty_state("No sensor records in range.", title="Empty Window", suggestion="Widen date filter.")
render_error_state("Database unavailable.")
"""
    at = AppTest.from_string(script, default_timeout=10).run()
    assert not at.exception
    assert any("Test Header" in t.value for t in at.title)
    assert any("No sensor records in range." in i.value for i in at.info)
    assert any("Widen date filter." in i.value for i in at.info)
    assert any("Database unavailable." in e.value for e in at.error)
    assert render_freshness_badge("LIVE").startswith("LIVE")
