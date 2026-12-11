"""Shared Streamlit UI helpers, banners, and freshness badges."""

from __future__ import annotations

import streamlit as st

from src.config import PROTOTYPE_DISCLAIMER


def render_app_header(title: str, subtitle: str) -> None:
    """Render standardized page heading and prototype safety disclaimer."""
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
