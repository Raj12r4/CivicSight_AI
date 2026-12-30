"""Light Enterprise Smart-City SaaS Design System for CivicSight AI.

Visual identity:
- Sidebar: Deep Navy (#101B33)
- Main Canvas: Very Light Grey (#F5F7FB)
- Cards: Pure White (#FFFFFF) with subtle #E2E8F0 borders & soft shadow
- Primary Accent: Modern Blue (#356AE6)
- Secondary Accent: Teal (#13B8A6)
- Typography: Inter + crisp system sans-serif fallback
"""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0F172A;
}

.stApp {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

/* Deep Navy Sidebar (#101B33) */
section[data-testid="stSidebar"] {
    background-color: #101B33 !important;
    border-right: 1px solid #1E2D4D;
}
section[data-testid="stSidebar"] > div {
    background-color: #101B33 !important;
}
section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.12) !important;
}

.cs-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.25rem 0 1rem 0;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
.cs-logo-mark {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: linear-gradient(135deg, #356AE6 0%, #13B8A6 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(53, 106, 230, 0.35);
}
.cs-brand-name {
    font-size: 1.12rem;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin: 0;
}
.cs-brand-tag {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5EEAD4 !important;
    margin: 0.12rem 0 0 0;
}

.cs-nav-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8 !important;
    margin: 0.5rem 0 0.4rem 0.25rem;
}

/* Sidebar radio navigation styled as crisp SaaS menu items */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.3rem;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    border: 1px solid transparent;
    background: transparent;
    transition: all 0.15s ease;
    width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.07);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #356AE6 !important;
    border-color: #356AE6 !important;
    box-shadow: 0 3px 10px rgba(53, 106, 230, 0.35);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    color: #CBD5E1 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    box-shadow: none !important;
    padding: 0.6rem 0.75rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p {
    color: #94A3B8 !important;
    font-size: 0.68rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 1.2rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
}
.cs-sidebar-footer {
    margin-top: 1.2rem;
    padding-top: 0.8rem;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.74rem;
    color: #94A3B8 !important;
    line-height: 1.5;
}

/* Executive top header */
.cs-header-bar {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.2rem 1.55rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.cs-header-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #356AE6;
    margin-bottom: 0.25rem;
}
.cs-header-bar h1 {
    margin: 0;
    font-size: 1.6rem;
    font-weight: 700;
    color: #101B33;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.cs-header-bar p {
    margin: 0.3rem 0 0 0;
    font-size: 0.92rem;
    color: #64748B;
}
.cs-date-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.4rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: #334155;
    white-space: nowrap;
}

/* 4 Distinct KPI Stat Cards */
.cs-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    height: 100%;
    position: relative;
    overflow: hidden;
}
.cs-kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3.5px;
}
.cs-kpi-blue::before { background: #356AE6; }
.cs-kpi-amber::before { background: #F59E0B; }
.cs-kpi-teal::before { background: #13B8A6; }
.cs-kpi-red::before { background: #EF4444; }
.cs-kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.6rem;
}
.cs-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.cs-kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.cs-icon-blue { background: rgba(53, 106, 230, 0.11); color: #356AE6; }
.cs-icon-amber { background: rgba(245, 158, 11, 0.13); color: #D97706; }
.cs-icon-teal { background: rgba(19, 184, 166, 0.13); color: #0D9488; }
.cs-icon-red { background: rgba(239, 68, 68, 0.12); color: #DC2626; }
.cs-kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #101B33;
    line-height: 1.1;
    margin: 0;
}
.cs-kpi-sub {
    font-size: 0.78rem;
    font-weight: 500;
    color: #64748B;
    margin-top: 0.45rem;
}

/* White section cards */
.cs-section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.15rem 1.35rem 0.65rem 1.35rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.035);
}
.cs-card-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #101B33;
    margin: 0 0 0.18rem 0;
}
.cs-card-subtitle {
    font-size: 0.82rem;
    color: #64748B;
    margin: 0 0 0.75rem 0;
}

/* Standard Streamlit metrics (on Report Issue / Documents pages) */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.035);
}
div[data-testid="stMetricLabel"] p {
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    color: #64748B !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
div[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    font-weight: 700 !important;
    color: #101B33 !important;
}

/* Stepper bar */
.cs-stepper {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin: 0.25rem 0 1.2rem 0;
}
.cs-step {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.38rem 0.82rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    color: #64748B;
}
.cs-step.done {
    background: rgba(19, 184, 166, 0.12);
    border-color: #13B8A6;
    color: #0F766E;
}
.cs-step.active {
    background: #356AE6;
    border-color: #356AE6;
    color: #FFFFFF;
    box-shadow: 0 3px 10px rgba(53, 106, 230, 0.28);
}

/* Clean step section banner on Report Issue page */
.cs-form-step {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 3.5px solid #356AE6;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    margin: 1rem 0 0.7rem 0;
}
.cs-form-step-tag {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #356AE6;
    background: rgba(53, 106, 230, 0.1);
    border-radius: 6px;
    padding: 0.18rem 0.5rem;
}
.cs-form-step-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #101B33;
}

/* Badges */
.cs-badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.cs-badge-high { background: rgba(239, 68, 68, 0.12); color: #B91C1C; border: 1px solid rgba(239, 68, 68, 0.35); }
.cs-badge-medium { background: rgba(245, 158, 11, 0.14); color: #B45309; border: 1px solid rgba(245, 158, 11, 0.38); }
.cs-badge-low { background: rgba(19, 184, 166, 0.14); color: #0F766E; border: 1px solid rgba(19, 184, 166, 0.38); }
.cs-badge-teal { background: rgba(53, 106, 230, 0.12); color: #1D4ED8; border: 1px solid rgba(53, 106, 230, 0.32); }
.cs-badge-slate { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

/* Buttons & Expanders */
button[kind="primary"] {
    background-color: #356AE6 !important;
    border-color: #356AE6 !important;
    color: #FFFFFF !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 6px rgba(53, 106, 230, 0.25);
}
button[kind="primary"]:hover {
    background-color: #2856C4 !important;
    border-color: #2856C4 !important;
}
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #1E293B !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 11px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
}
div[data-testid="stFileUploader"] section {
    background: #FFFFFF;
    border: 2px dashed #CBD5E1;
    border-radius: 12px;
    padding: 1.1rem;
}

/* Responsive */
@media (max-width: 768px) {
    .block-container {
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }
    .cs-header-bar {
        padding: 0.95rem 1rem;
    }
    .cs-header-bar h1 {
        font-size: 1.32rem;
    }
    .cs-kpi-value {
        font-size: 1.65rem;
    }
}
</style>
"""

LOGO_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2L2 7l10 5 10-5-10-5z"/>
  <path d="M2 17l10 5 10-5"/>
  <path d="M2 12l10 5 10-5"/>
</svg>
"""

KPI_ICONS = {
    "blue": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "amber": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "teal": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "red": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
}


def inject_design_system() -> None:
    """Inject the CivicSight AI light SaaS + deep-navy sidebar CSS."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(eyebrow: str, title: str, subtitle: str, date_label: str = "") -> None:
    """Render a crisp white SaaS page header with optional current date pill."""
    date_html = f'<div class="cs-date-pill">{date_label}</div>' if date_label else ""
    st.markdown(
        f'<div class="cs-header-bar">'
        f'<div><div class="cs-header-eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>"
        f"{date_html}</div>",
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, accent: str = "blue") -> None:
    """Render a visually distinct white KPI summary card with top accent bar & SVG icon."""
    icon_svg = KPI_ICONS.get(accent, KPI_ICONS["blue"])
    st.markdown(
        f'<div class="cs-kpi-card cs-kpi-{accent}">'
        f'<div class="cs-kpi-top">'
        f'<span class="cs-kpi-label">{label}</span>'
        f'<span class="cs-kpi-icon cs-icon-{accent}">{icon_svg}</span>'
        f"</div>"
        f'<div class="cs-kpi-value">{value}</div>'
        f'<div class="cs-kpi-sub">{subtext}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_section_card_header(title: str, subtitle: str = "") -> None:
    """Render a clean card title & subtitle above a chart, map, or table."""
    sub_html = f'<p class="cs-card-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="cs-card-title">{title}</div>{sub_html}',
        unsafe_allow_html=True,
    )


def render_form_step(step_tag: str, title: str) -> None:
    """Render a crisp guided-workflow step banner on the Report Issue page."""
    st.markdown(
        f'<div class="cs-form-step">'
        f'<span class="cs-form-step-tag">{step_tag}</span>'
        f'<span class="cs-form-step-title">{title}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_stage_stepper(stages: list[tuple[str, str]], active_index: int) -> None:
    """Render a compact horizontal workflow stepper."""
    items_html = []
    for idx, (num, label) in enumerate(stages):
        if idx < active_index:
            cls = "cs-step done"
        elif idx == active_index:
            cls = "cs-step active"
        else:
            cls = "cs-step"
        items_html.append(f'<span class="{cls}">{num}. {label}</span>')
    st.markdown(f'<div class="cs-stepper">{"".join(items_html)}</div>', unsafe_allow_html=True)


def badge_html(text: str, variant: str = "slate") -> str:
    """Return an inline pill badge HTML span."""
    return f'<span class="cs-badge cs-badge-{variant}">{text}</span>'
