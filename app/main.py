"""Streamlit frontend entry point for CivicSight AI (Phase 3).

Includes:
- Phase 1: Image upload, preview, metadata, and issue description
- Phase 2: Gemini Vision multimodal analysis with timeout, retry & fallback
- Phase 3: Interactive dark-themed location map, structured municipal complaint
  generation, SQLite report persistence, and a Saved Reports Dashboard

Run locally with:
    streamlit run app/main.py
"""

from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import altair as alt
import folium
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
from streamlit_folium import st_folium
from streamlit_js_eval import streamlit_js_eval

# Ensure the project root is on sys.path so imports work cleanly from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.styles import (
    LOGO_SVG,
    badge_html,
    inject_design_system,
    render_form_step,
    render_kpi_card,
    render_page_header,
    render_section_card_header,
    render_stage_stepper,
)
from app.config import (
    APP_SUBTITLE,
    APP_TITLE,
    CANONICAL_ISSUE_CATEGORIES,
    DEFAULT_MAP_LAT,
    DEFAULT_MAP_LON,
    DEFAULT_MAP_ZOOM,
    GEMINI_MODEL,
    ISSUE_CATEGORIES,
    PROCESSED_DOCS_DIR,
    RAG_MIN_RELEVANCE_SCORE,
    RAG_TOP_K,
    REPORTS_DB_PATH,
    REPORT_STATUSES,
    SUPPORTED_IMAGE_TYPES,
)
from src.multimodal import (
    MultimodalAnalysisResult,
    run_multimodal_analysis,
)
from src.rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentProcessingError,
    EmptyDocumentError,
    InvalidPDFError,
    ProcessedDocument,
    RetrievalError,
    build_rag_query,
    is_ocr_available,
    list_processed_documents,
    load_embedding_model,
    process_and_save_pdf,
    retrieve_relevant_chunks,
)
from src.reports import (
    CivicReport,
    GEOLOCATION_JS,
    LocationDetails,
    ReportStore,
    StructuredComplaint,
    build_category_distribution,
    build_recent_complaints_rows,
    build_severity_distribution,
    build_trend_series,
    compute_dashboard_metrics,
    compute_image_hash,
    filter_reports,
    format_complaint_text,
    generate_complaint_pdf,
    generate_structured_complaint,
    generate_submission_id,
    get_mappable_reports,
    parse_geolocation_result,
    parse_report_datetime,
    reverse_geocode,
    save_evidence_image,
    validate_complaint_consistency,
)
from src.vision import (
    CivicIssueAnalysis,
    InvalidImageError,
    InvalidResponseError,
    MissingAPIKeyError,
    ServiceUnavailableError,
    VisionAnalysisError,
    analyze_civic_image,
)

SEVERITY_COLORS = {
    "Low": "🟢 Low",
    "Medium": "🟡 Medium",
    "High": "🔴 High",
}

MARKER_COLORS = {
    "Low": "green",
    "Medium": "orange",
    "High": "red",
}

FILTER_CATEGORIES = ("All",) + CANONICAL_ISSUE_CATEGORIES


def _format_category_display(analysis: CivicIssueAnalysis) -> str:
    """Format an analysis category nicely, showing custom labels when present."""
    if analysis.issue_category == "other" and analysis.custom_issue_label and analysis.custom_issue_label.strip():
        return f"Other ({analysis.custom_issue_label.strip()})"
    return analysis.issue_category.title()


def get_report_store() -> ReportStore:
    """Return a cached ReportStore connected to the configured SQLite database."""
    if "report_store" not in st.session_state:
        st.session_state["report_store"] = ReportStore(REPORTS_DB_PATH)
    return st.session_state["report_store"]


@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    """Load and cache the Sentence Transformers embedding model once per server."""
    return load_embedding_model()


def render_relevant_guidelines_section(
    analysis: CivicIssueAnalysis,
    user_description: str,
) -> None:
    """Retrieve and display top matching municipal guidelines using FAISS RAG."""
    st.divider()
    st.subheader("Relevant Municipal Guidelines")

    query = build_rag_query(
        issue_category=analysis.issue_category,
        user_description=user_description,
        observations=analysis.visible_observations,
        custom_issue_label=analysis.custom_issue_label,
    )
    if not query:
        st.info("No strongly matching municipal guideline found.")
        return

    # Cache retrieval results per unique query so map clicks don't re-run FAISS.
    if st.session_state.get("rag_query") != query:
        rag_error: Optional[str] = None
        results = []
        status_box = st.empty()
        try:
            with status_box.container():
                with st.spinner("Searching municipal guidelines..."):
                    model = get_cached_embedding_model()
                    results = retrieve_relevant_chunks(
                        query=query,
                        top_k=RAG_TOP_K,
                        min_score=RAG_MIN_RELEVANCE_SCORE,
                        embedding_model=model,
                    )
        except RetrievalError as exc:
            rag_error = str(exc)
        except Exception:
            rag_error = (
                "Unable to retrieve municipal guidelines right now. "
                "Please ensure the FAISS vector index is built in data/vector_store/."
            )
        finally:
            status_box.empty()

        st.session_state["rag_query"] = query
        st.session_state["rag_results"] = results
        st.session_state["rag_error"] = rag_error

    if st.session_state.get("rag_error"):
        st.warning(st.session_state["rag_error"])
        return

    matches = st.session_state.get("rag_results", [])
    if not matches:
        st.info("No strongly matching municipal guideline found.")
        st.caption(
            f"Minimum cosine similarity threshold: {RAG_MIN_RELEVANCE_SCORE:.2f}. "
            "Upload guidelines relevant to this issue category in the Municipal Documents tab."
        )
        return

    st.caption(
        f"Showing {len(matches)} relevant excerpt(s) (cosine similarity ≥ "
        f"{RAG_MIN_RELEVANCE_SCORE:.2f})."
    )
    for item in matches:
        header = (
            f"#{item.rank} | {item.filename} | Chunk ID: {item.chunk_id} | "
            f"Relevance Score: {item.score:.4f}"
        )
        with st.expander(header, expanded=(item.rank == 1)):
            st.markdown(
                f"**Source PDF:** `{item.filename}` &nbsp;•&nbsp; "
                f"**Chunk ID:** `{item.chunk_id}` &nbsp;•&nbsp; "
                f"**Relevance Score:** `{item.score:.4f}`"
            )
            st.write(item.text)


def configure_page() -> None:
    """Configure Streamlit page title, icon, layout, and premium design system."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🏙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_design_system()


def render_sidebar(store: ReportStore) -> str:
    """Render fixed deep-navy SaaS sidebar navigation and branding."""
    stats = store.get_summary_stats()
    saved_docs = list_processed_documents(PROCESSED_DOCS_DIR)
    with st.sidebar:
        st.markdown(
            f'<div class="cs-sidebar-brand">'
            f'<div class="cs-logo-mark">{LOGO_SVG}</div>'
            f'<div><p class="cs-brand-name">CivicSight AI</p>'
            f'<p class="cs-brand-tag">Smart City Platform</p></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="cs-nav-label">Workspace</div>', unsafe_allow_html=True)
        selected_page = st.radio(
            "Navigation",
            options=("Dashboard", "Report Issue", "Municipal Documents"),
            index=0,
            label_visibility="collapsed",
            key="nav_page",
        )

        st.divider()
        st.markdown('<div class="cs-nav-label">Live Snapshot</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        col_a.metric("Total", stats["total"])
        col_b.metric("Pending", stats["submitted"] + stats["in_review"])
        col_c, col_d = st.columns(2)
        col_c.metric("Resolved", stats["resolved"])
        col_d.metric("High Sev.", stats["high_severity"])

        st.divider()
        with st.expander("Supported Categories", expanded=False):
            for category in ISSUE_CATEGORIES:
                st.markdown(f"- {category}")

        st.markdown(
            f'<div class="cs-sidebar-footer">'
            f"<strong>CivicSight AI</strong> &middot; v2.0<br>"
            f"Knowledge Base: {len(saved_docs)} PDF(s)<br>"
            f"Model: {GEMINI_MODEL}"
            f"</div>",
            unsafe_allow_html=True,
        )
    return selected_page


def render_header() -> None:
    """Fallback header helper kept for compatibility."""
    render_page_header(
        eyebrow="Civic Intelligence Platform",
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
    )


def render_image_preview(uploaded_file) -> Optional[Image.Image]:
    """Safely open and display the uploaded image with basic metadata."""
    try:
        image = Image.open(uploaded_file)
    except UnidentifiedImageError:
        st.error(
            "The uploaded file could not be read as a valid image. "
            "Please upload a JPG, PNG, or WEBP file."
        )
        return None

    st.subheader("Uploaded Image Preview")
    st.image(
        image,
        caption=f"{uploaded_file.name} ({image.width}×{image.height} px)",
        use_container_width=True,
    )

    col_format, col_size = st.columns(2)
    col_format.metric("Image Format", image.format or "Unknown")
    file_size_kb = uploaded_file.size / 1024
    col_size.metric("File Size", f"{file_size_kb:.1f} KB")
    return image


def render_bullet_section(title: str, items: list[str], empty_message: str) -> None:
    """Render a section heading followed by a bullet list."""
    st.markdown(f"#### {title}")
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption(empty_message)


AGREEMENT_BADGES = {
    "Match": "🟢 Match",
    "Partial Match": "🟡 Partial Match",
    "Contradiction": "🔴 Contradiction",
    "Insufficient Evidence": "⚪ Insufficient Evidence",
}


def render_multimodal_analysis_view(result: MultimodalAnalysisResult) -> None:
    """Render the unified Phase 5 multimodal analysis in 6 distinct sections.

    Keeps visual evidence, citizen text, and municipal guidelines strictly
    separate and never exposes raw structured JSON in the UI.
    """
    st.divider()
    st.subheader("Multimodal Civic Issue Analysis")

    # Top KPI summary
    col_cat, col_sev, col_conf = st.columns(3)
    col_cat.metric("Detected Category", _format_category_display(result.vision_analysis))
    col_sev.metric(
        "Estimated Severity",
        SEVERITY_COLORS.get(result.estimated_severity, result.estimated_severity),
    )
    col_conf.metric("AI Confidence", f"{result.confidence_score * 100:.0f}%")

    # 1. Image Analysis
    st.markdown("### 1. Image Analysis")
    st.write(result.image_analysis_summary)
    col_vis, col_safe = st.columns(2)
    with col_vis:
        render_bullet_section(
            "Visual Evidence",
            result.visual_evidence,
            "No specific visual evidence returned.",
        )
    with col_safe:
        render_bullet_section(
            "Potential Public Safety Concerns",
            result.safety_concerns,
            "No specific safety concerns identified.",
        )
    if result.limitations_and_uncertainty:
        render_bullet_section(
            "Visual Limitations & Uncertainty",
            result.limitations_and_uncertainty,
            "",
        )

    # 2. Citizen Description
    st.markdown("### 2. Citizen Description")
    st.info(result.citizen_complaint_summary)

    # 3. Municipal Evidence
    st.markdown("### 3. Municipal Evidence")
    if result.guidelines_status == "retrieved" and result.municipal_guidelines:
        st.caption(result.guidelines_note)
        for item in result.municipal_guidelines:
            header = (
                f"#{item.rank} | {item.filename} | Chunk ID: {item.chunk_id} | "
                f"Relevance Score: {item.score:.4f}"
            )
            with st.expander(header, expanded=(item.rank == 1)):
                st.markdown(
                    f"**Source PDF:** `{item.filename}` &nbsp;•&nbsp; "
                    f"**Chunk ID:** `{item.chunk_id}` &nbsp;•&nbsp; "
                    f"**Relevance Score:** `{item.score:.4f}`"
                )
                st.write(item.excerpt)
    elif result.guidelines_status == "retrieval_error":
        st.warning(result.guidelines_note)
    else:
        st.info("No strongly matching municipal guideline found.")
        st.caption(result.guidelines_note)

    # 4. Multimodal Understanding
    st.markdown("### 4. Multimodal Understanding")
    st.write(result.consolidated_understanding)

    # 5. Evidence Consistency
    st.markdown("### 5. Evidence Consistency")
    badge = AGREEMENT_BADGES.get(result.agreement_status, result.agreement_status)
    st.markdown(f"**Agreement Status:** {badge}")
    st.write(result.consistency_explanation)
    if result.contradictions_or_inconsistencies:
        render_bullet_section(
            "Identified Contradictions or Inconsistencies",
            result.contradictions_or_inconsistencies,
            "",
        )

    # 6. Missing Information
    st.markdown("### 6. Missing Information")
    render_bullet_section(
        "Details Needed for a More Reliable Assessment",
        result.missing_information,
        "No major information gaps were flagged.",
    )

    st.info(
        "**Important Note:** Visual analysis from an ordinary photograph cannot "
        "verify exact geographical location, street addresses, or precise physical "
        "measurements. Municipal guidelines are supporting policy context, not visual proof."
    )


def render_analysis_dashboard(analysis: CivicIssueAnalysis) -> None:
    """Display the structured Gemini Vision result in a clean dashboard."""
    st.divider()
    st.subheader("AI Visual Analysis Dashboard")

    col_cat, col_sev, col_count = st.columns(3)
    col_cat.metric("Issue Category", _format_category_display(analysis))
    col_sev.metric(
        "Estimated Severity",
        SEVERITY_COLORS.get(analysis.estimated_severity, analysis.estimated_severity),
    )
    count_label = (
        str(analysis.estimated_issue_count)
        if analysis.estimated_issue_count is not None
        else "Not determinable"
    )
    col_count.metric("Visible Issue Count", count_label)

    col_obs, col_safety = st.columns(2)
    with col_obs:
        render_bullet_section(
            "Visible Observations",
            analysis.visible_observations,
            "No specific visual observations were returned.",
        )
    with col_safety:
        render_bullet_section(
            "Potential Public Safety Concerns",
            analysis.safety_concerns,
            "No specific safety concerns were identified.",
        )

    render_bullet_section(
        "Limitations & Uncertainty",
        analysis.limitations_and_uncertainty,
        "No specific image limitations were noted.",
    )

    st.info(
        "**Important Note:** Visual analysis from an ordinary photograph cannot "
        "verify exact geographical location, street addresses, or precise physical "
        "measurements (such as depth or width). Please select the exact location "
        "separately on the map below."
    )


def render_location_picker() -> LocationDetails:
    """Render a dark-themed interactive map with one-shot browser geolocation."""
    st.divider()
    st.subheader("Issue Location (User-Selected)")
    st.caption(
        "Use your current location or click on the map to pin the exact civic "
        "issue location. Location data is stored separately from Gemini's visual analysis."
    )

    # Initialize session state defaults safely
    if "selected_lat" not in st.session_state:
        st.session_state["selected_lat"] = float(DEFAULT_MAP_LAT)
    if "selected_lon" not in st.session_state:
        st.session_state["selected_lon"] = float(DEFAULT_MAP_LON)
    if "lat_input" not in st.session_state:
        st.session_state["lat_input"] = float(st.session_state["selected_lat"])
    if "lon_input" not in st.session_state:
        st.session_state["lon_input"] = float(st.session_state["selected_lon"])
    if "selected_address" not in st.session_state:
        st.session_state["selected_address"] = ""
    if "location_source" not in st.session_state:
        st.session_state["location_source"] = "user_selected"
    if "geo_request_id" not in st.session_state:
        st.session_state["geo_request_id"] = 0
    if "geo_request_active" not in st.session_state:
        st.session_state["geo_request_active"] = False

    # One-shot current-location button + privacy note
    col_geo_btn, col_geo_note = st.columns([1.2, 2.8])
    if col_geo_btn.button("📍 Use My Current Location"):
        st.session_state["geo_request_id"] += 1
        st.session_state["geo_request_active"] = True
        st.session_state.pop("geo_feedback", None)
        st.rerun()

    col_geo_note.caption(
        "🔒 **Privacy note:** Your location is accessed only after you click this "
        "button. CivicSight AI does not track your location continuously."
    )

    # Execute browser Geolocation API only while an explicit request is active
    if st.session_state.get("geo_request_active"):
        req_key = f"browser_geolocation_{st.session_state['geo_request_id']}"
        st.info("Requesting your current location from the browser...")
        raw_geo = streamlit_js_eval(js_expressions=GEOLOCATION_JS, key=req_key)
        coords, geo_error = parse_geolocation_result(raw_geo)

        if coords is not None:
            st.session_state["geo_request_active"] = False
            lat = coords["latitude"]
            lon = coords["longitude"]
            st.session_state["selected_lat"] = lat
            st.session_state["selected_lon"] = lon
            st.session_state["lat_input"] = lat
            st.session_state["lon_input"] = lon
            st.session_state["location_source"] = "browser_geolocation"

            with st.spinner("Looking up approximate street address..."):
                address = reverse_geocode(lat, lon)

            if address:
                st.session_state["selected_address"] = address
                accuracy_note = (
                    f" (approx. ±{coords['accuracy']:.0f} m)"
                    if "accuracy" in coords
                    else ""
                )
                st.session_state["geo_feedback"] = (
                    "success",
                    f"Current location detected{accuracy_note}. You can still click "
                    "the map or edit the fields below to adjust the exact issue spot.",
                )
            else:
                st.session_state["geo_feedback"] = (
                    "warning",
                    "Current coordinates were detected, but the approximate street "
                    "address could not be looked up right now. You can enter it "
                    "manually or adjust the marker on the map.",
                )
            st.rerun()
        elif geo_error is not None:
            st.session_state["geo_request_active"] = False
            st.session_state["geo_feedback"] = ("error", geo_error)
            st.rerun()

    # Show latest geolocation feedback message (if any)
    if "geo_feedback" in st.session_state:
        level, msg = st.session_state["geo_feedback"]
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    current_lat = float(st.session_state["selected_lat"])
    current_lon = float(st.session_state["selected_lon"])
    is_default_view = (
        abs(current_lat - float(DEFAULT_MAP_LAT)) < 1e-6
        and abs(current_lon - float(DEFAULT_MAP_LON)) < 1e-6
    )
    zoom_level = DEFAULT_MAP_ZOOM if is_default_view else 16

    marker_label = (
        "Detected Location (click map to adjust)"
        if st.session_state["location_source"] == "browser_geolocation"
        else "Selected Civic Issue Location"
    )
    marker_color = (
        "blue"
        if st.session_state["location_source"] == "browser_geolocation"
        else "red"
    )

    location_map = folium.Map(
        location=[current_lat, current_lon],
        zoom_start=zoom_level,
        tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    )
    folium.Marker(
        location=[current_lat, current_lon],
        popup=marker_label,
        tooltip="Click anywhere on the map to adjust the marker",
        icon=folium.Icon(color=marker_color, icon="info-sign"),
    ).add_to(location_map)

    map_state = st_folium(
        location_map,
        height=380,
        use_container_width=True,
        key="issue_location_map",
    )

    # Allow manual adjustment by clicking on the map
    if map_state and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        clicked_lat = round(float(clicked["lat"]), 6)
        clicked_lon = round(float(clicked["lng"]), 6)
        if clicked_lat != current_lat or clicked_lon != current_lon:
            st.session_state["selected_lat"] = clicked_lat
            st.session_state["selected_lon"] = clicked_lon
            st.session_state["lat_input"] = clicked_lat
            st.session_state["lon_input"] = clicked_lon
            st.session_state["location_source"] = "user_selected"
            st.session_state.pop("geo_feedback", None)
            st.rerun()

    col_lat, col_lon = st.columns(2)
    lat_input = col_lat.number_input(
        "Latitude",
        min_value=-90.0,
        max_value=90.0,
        format="%.6f",
        key="lat_input",
    )
    lon_input = col_lon.number_input(
        "Longitude",
        min_value=-180.0,
        max_value=180.0,
        format="%.6f",
        key="lon_input",
    )
    st.session_state["selected_lat"] = float(lat_input)
    st.session_state["selected_lon"] = float(lon_input)

    address_input = st.text_input(
        "Address / Landmark (optional)",
        placeholder="Example: Opposite City Bus Stand, MG Road, Near Sector 4 Signal",
        key="selected_address",
    )

    return LocationDetails(
        latitude=float(lat_input),
        longitude=float(lon_input),
        address=address_input,
        source=st.session_state["location_source"],
    )


def render_complaint_preview(
    complaint: StructuredComplaint,
    report_code: str = "",
    *,
    status: str = "Submitted",
    image_bytes: Optional[bytes] = None,
    image_path: str = "",
) -> None:
    """Display a structured municipal complaint card with PDF and text export."""
    ref_id = report_code or complaint.complaint_id or "DRAFT"
    st.markdown(f"**Complaint ID:** `{ref_id}` &nbsp;•&nbsp; **Generated:** {complaint.generated_at}")
    st.markdown(f"**To:** {complaint.department}")
    st.markdown(f"**Title:** {complaint.subject}")
    st.markdown(f"**Location (User-Selected):** {complaint.location_summary}")
    st.markdown(
        f"**Category:** {complaint.issue_category} | "
        f"**Severity:** {complaint.estimated_severity} (visual estimate)"
    )

    # Display attached photographic evidence when available
    if image_bytes:
        st.image(image_bytes, caption=f"Attached Evidence: {complaint.evidence_image_filename or 'uploaded photo'}", width=360)
    elif image_path and Path(image_path).exists():
        st.image(image_path, caption=f"Attached Evidence: {complaint.evidence_image_filename or Path(image_path).name}", width=360)

    col_obs, col_safety = st.columns(2)
    with col_obs:
        render_bullet_section(
            "Visual Observations",
            complaint.visual_observations,
            "No specific observations recorded.",
        )
    with col_safety:
        render_bullet_section(
            "Safety Concerns",
            complaint.safety_concerns,
            "No specific safety concerns recorded.",
        )

    if complaint.ai_findings:
        render_bullet_section(
            "AI-Generated Findings",
            complaint.ai_findings,
            "No additional multimodal findings recorded.",
        )

    st.markdown("#### Recommended Corrective Action")
    st.write(complaint.recommended_action)

    st.markdown("#### Municipal Guideline References")
    if complaint.guideline_references:
        for ref in complaint.guideline_references:
            page_str = f" | Page: {ref['page_number']}" if ref.get("page_number") else ""
            score_val = ref.get("score")
            score_str = f" | Score: {float(score_val):.4f}" if isinstance(score_val, (int, float)) else ""
            st.markdown(
                f"- **{ref.get('filename', 'Unknown PDF')}** "
                f"(Chunk ID: `{ref.get('chunk_id', 'N/A')}`{page_str}{score_str})"
            )
    else:
        st.caption(
            complaint.guidelines_note
            or "No strongly matching municipal guideline found in indexed documents."
        )

    with st.expander("Limitations & Disclaimers"):
        for note in complaint.limitations_and_disclaimers:
            st.markdown(f"- {note}")

    col_pdf, col_txt = st.columns(2)
    pdf_bytes = generate_complaint_pdf(
        complaint,
        report_code=ref_id,
        status=status,
        image_bytes=image_bytes,
        image_path=image_path or None,
    )
    col_pdf.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name=f"{ref_id}.pdf",
        mime="application/pdf",
        type="primary",
        key=f"download_pdf_{ref_id}",
    )

    complaint_text = format_complaint_text(complaint, report_code=ref_id)
    col_txt.download_button(
        label="Download Complaint (.txt)",
        data=complaint_text,
        file_name=f"{ref_id}.txt",
        mime="text/plain",
        key=f"download_txt_{ref_id}",
    )


def render_report_issue_tab(store: ReportStore) -> None:
    """Render the main issue reporting workflow (Phases 1–3)."""
    render_form_step("STEP 1", "Upload Photographic Evidence")
    uploaded_file = st.file_uploader(
        "Upload a photo of the civic issue",
        type=list(SUPPORTED_IMAGE_TYPES),
        help="Supported formats: JPG, JPEG, PNG, and WEBP.",
    )

    if uploaded_file is not None:
        render_image_preview(uploaded_file)

    render_form_step("STEP 2", "Describe the Issue")
    selected_category_option = st.selectbox(
        "Issue Category (optional hint)",
        options=("Auto-detect (AI)",) + ISSUE_CATEGORIES,
        help="Let Gemini Vision detect the issue automatically, or select a category hint including 'Other / Custom Issue'.",
        key="selected_issue_category_hint",
    )
    custom_issue_hint = ""
    if selected_category_option == "Other / Custom Issue":
        custom_issue_hint = st.text_input(
            "Custom Issue Name (optional)",
            placeholder="Example: Exposed electrical wiring, broken bus shelter, stray debris...",
            key="custom_issue_name_input",
        )

    if selected_category_option == "Auto-detect (AI)":
        category_hint = ""
    elif selected_category_option == "Other / Custom Issue":
        category_hint = custom_issue_hint.strip() or "Other / Custom Issue"
    else:
        category_hint = selected_category_option

    issue_description = st.text_area(
        "Describe the civic issue",
        placeholder=(
            "Example: Large pothole near the main bus stop on MG Road, "
            "filled with rainwater, causing traffic slowdowns."
        ),
        height=130,
    )

    if issue_description.strip():
        st.info(issue_description.strip())

    # Clear cached AI output & draft complaint if user removes the image
    if uploaded_file is None:
        st.session_state.pop("vision_analysis", None)
        st.session_state.pop("multimodal_result", None)
        st.session_state.pop("draft_complaint", None)
        st.session_state.pop("draft_submission_id", None)
        st.session_state.pop("pending_duplicate_matches", None)
        st.session_state.pop("submission_feedback", None)
        st.session_state.pop("rag_query", None)
        st.session_state.pop("rag_results", None)
        st.session_state.pop("rag_error", None)
        st.session_state["is_submitting"] = False

    # STEP 3: Location selection strictly ABOVE AI analysis button
    render_form_step("STEP 3", "Select or Detect Issue Location")
    selected_location = render_location_picker()

    render_form_step("STEP 4", "Run Multimodal AI Analysis")
    col_review, col_analyze = st.columns(2)
    review_clicked = col_review.button("Review Input")
    analyze_clicked = col_analyze.button("Analyze with AI", type="primary")

    if review_clicked:
        if uploaded_file is None and not issue_description.strip():
            st.warning("Please upload an image and/or enter a description first.")
        elif uploaded_file is None:
            st.warning("Description received. Please also upload an image.")
        elif not issue_description.strip():
            st.warning("Image uploaded. Please add a brief description of the issue.")
        else:
            st.success(
                "Input captured successfully! Click **Analyze with AI** to inspect "
                "the photograph with Gemini Vision."
            )

    if analyze_clicked:
        if uploaded_file is None:
            st.warning("Please upload a civic issue photograph before analyzing.")
        else:
            analysis_error: Optional[str] = None
            status_placeholder = st.empty()
            try:
                with status_placeholder.container():
                    with st.spinner("Running multimodal analysis (Vision + RAG + Reasoning)..."):
                        try:
                            emb_model = get_cached_embedding_model()
                        except Exception:
                            emb_model = None

                        mm_result = run_multimodal_analysis(
                            uploaded_file,
                            description=issue_description,
                            category_hint=category_hint,
                            embedding_model=emb_model,
                        )
                        st.session_state["multimodal_result"] = mm_result
                        st.session_state["vision_analysis"] = mm_result.vision_analysis
                        st.session_state.pop("draft_complaint", None)
                        st.session_state.pop("draft_submission_id", None)
                        st.session_state.pop("pending_duplicate_matches", None)
                        st.session_state.pop("submission_feedback", None)
                        st.session_state.pop("rag_query", None)
                        st.session_state.pop("rag_results", None)
                        st.session_state.pop("rag_error", None)
                        st.session_state["is_submitting"] = False
            except (
                MissingAPIKeyError,
                InvalidImageError,
                InvalidResponseError,
                ServiceUnavailableError,
                VisionAnalysisError,
            ) as exc:
                analysis_error = str(exc)
            except Exception:
                analysis_error = (
                    "An unexpected error occurred while analyzing the image. "
                    "Please try again."
                )
            finally:
                status_placeholder.empty()

            if analysis_error:
                st.error(analysis_error)

    if "multimodal_result" in st.session_state:
        render_multimodal_analysis_view(st.session_state["multimodal_result"])
    elif "vision_analysis" in st.session_state:
        render_analysis_dashboard(st.session_state["vision_analysis"])
        render_relevant_guidelines_section(
            st.session_state["vision_analysis"],
            issue_description,
        )

    # STEP 5: Review, Confirm & Submit
    render_form_step("STEP 5", "Review, Generate & Submit Municipal Complaint")
    if "vision_analysis" not in st.session_state:
        st.caption(
            "Run **Analyze with AI** on an uploaded photo first to generate a "
            "structured municipal complaint using the analysis and your selected location."
        )
        return

    vision_analysis: CivicIssueAnalysis = st.session_state["vision_analysis"]
    multimodal_result = st.session_state.get("multimodal_result")
    consistency = validate_complaint_consistency(
        vision_analysis,
        user_description=issue_description,
        multimodal_result=multimodal_result,
    )

    if consistency.is_mismatch:
        st.warning(consistency.warning_message)
        if consistency.contradictions:
            for item in consistency.contradictions:
                st.caption(f"- {item}")

    default_cat_idx = (
        list(CANONICAL_ISSUE_CATEGORIES).index(vision_analysis.issue_category)
        if vision_analysis.issue_category in CANONICAL_ISSUE_CATEGORIES
        else 0
    )
    confirmed_category = st.selectbox(
        "Confirm or Correct Final Issue Category",
        options=CANONICAL_ISSUE_CATEGORIES,
        index=default_cat_idx,
        format_func=lambda c: "Other / Custom Issue" if c == "other" else c.title(),
        help="Your original description is always preserved. Correct the category here if needed.",
        key="confirmed_complaint_category",
    )
    confirmed_custom_label = ""
    if confirmed_category == "other":
        confirmed_custom_label = st.text_input(
            "Custom Issue Category Label",
            value=vision_analysis.custom_issue_label or "",
            placeholder="Example: Broken Bus Shelter",
            key="confirmed_custom_label_input",
        )

    mismatch_acknowledged = True
    if consistency.is_mismatch:
        mismatch_acknowledged = st.checkbox(
            "I have reviewed the mismatch and confirm the selected category above is correct.",
            value=False,
            key="confirm_mismatch_resolution",
        )

    if st.button(
        "Generate Structured Complaint",
        type="primary",
        disabled=not mismatch_acknowledged,
    ):
        complaint = generate_structured_complaint(
            analysis=vision_analysis,
            location=selected_location,
            user_description=issue_description,
            multimodal_result=multimodal_result,
            image_filename=uploaded_file.name if uploaded_file is not None else "",
            confirmed_category=confirmed_category,
            confirmed_custom_label=confirmed_custom_label.strip() or None,
        )
        st.session_state["draft_complaint"] = complaint
        st.session_state["draft_location"] = selected_location
        st.session_state["draft_submission_id"] = generate_submission_id()
        st.session_state["is_submitting"] = False
        st.session_state.pop("pending_duplicate_matches", None)
        st.session_state.pop("submission_feedback", None)

    if "draft_complaint" in st.session_state:
        draft: StructuredComplaint = st.session_state["draft_complaint"]
        draft_location: LocationDetails = st.session_state.get(
            "draft_location", selected_location
        )
        submission_id: str = st.session_state.setdefault(
            "draft_submission_id", generate_submission_id()
        )
        is_submitting = bool(st.session_state.get("is_submitting", False))
        image_bytes = uploaded_file.getvalue() if uploaded_file is not None else b""
        image_hash = compute_image_hash(image_bytes)
        render_complaint_preview(
            draft,
            image_bytes=image_bytes or None,
        )

        def _begin_submission(*, force_duplicate: bool = False) -> None:
            st.session_state["is_submitting"] = True
            st.session_state["submit_requested"] = True
            st.session_state["force_duplicate_submit"] = force_duplicate
            st.session_state.pop("submission_feedback", None)

        # Primary Submit Report button — disabled immediately while submitting
        st.button(
            "Submitting Report..." if is_submitting else "Submit Report",
            type="primary",
            disabled=is_submitting,
            on_click=_begin_submission,
            kwargs={"force_duplicate": False},
            key="submit_report_btn",
        )

        # Handle queued submission with try/except/finally & spinner
        if st.session_state.pop("submit_requested", False):
            force_duplicate = bool(st.session_state.pop("force_duplicate_submit", False))
            status_box = st.empty()
            try:
                with status_box.container():
                    with st.spinner("Submitting Report..."):
                        # 1. Server-side idempotency check
                        existing = store.get_by_submission_id(submission_id)
                        if existing is not None:
                            st.session_state["submission_feedback"] = (
                                "info",
                                f"This report was already submitted as **{existing.report_code}**. "
                                "No duplicate record was created.",
                            )
                            st.session_state.pop("pending_duplicate_matches", None)
                        else:
                            # 2. Duplicate report detection (unless user explicitly confirmed)
                            duplicates = (
                                []
                                if force_duplicate
                                else store.find_duplicate_reports(
                                    analysis=st.session_state["vision_analysis"],
                                    location=draft_location,
                                    user_description=issue_description,
                                    image_hash=image_hash,
                                )
                            )
                            if duplicates:
                                st.session_state["pending_duplicate_matches"] = duplicates
                            else:
                                evidence_path = save_evidence_image(
                                    image_bytes,
                                    uploaded_file.name if uploaded_file is not None else "evidence.png",
                                    draft.complaint_id or submission_id,
                                )
                                saved_report = store.create_report(
                                    analysis=st.session_state["vision_analysis"],
                                    location=draft_location,
                                    complaint=draft,
                                    image_filename=(
                                        uploaded_file.name if uploaded_file is not None else ""
                                    ),
                                    image_hash=image_hash,
                                    evidence_image_path=evidence_path,
                                    user_description=issue_description,
                                    submission_id=submission_id,
                                )
                                st.session_state.pop("pending_duplicate_matches", None)
                                st.session_state["submission_feedback"] = (
                                    "success",
                                    f"Report **{saved_report.report_code}** submitted "
                                    "to the Saved Reports Dashboard!",
                                )
            except Exception:
                st.session_state["submission_feedback"] = (
                    "error",
                    "Failed to submit the report due to a storage error. "
                    "Please click **Submit Report** to retry.",
                )
            finally:
                st.session_state["is_submitting"] = False
                status_box.empty()
            st.rerun()

        # Duplicate warning & explicit user decision controls
        if "pending_duplicate_matches" in st.session_state:
            matches = st.session_state["pending_duplicate_matches"]
            st.warning(
                "A similar report already exists at this location. Do you want to continue?"
            )
            match_refs = ", ".join(m.report_code for m in matches[:3])
            st.caption(f"Matching existing report(s): {match_refs}")

            col_cancel, col_confirm = st.columns(2)
            if col_cancel.button("Cancel", key="cancel_duplicate_btn"):
                st.session_state.pop("pending_duplicate_matches", None)
                st.session_state["submission_feedback"] = (
                    "info",
                    "Submission canceled. The existing report was kept unchanged.",
                )
                st.rerun()
            col_confirm.button(
                "Submit Separate Report",
                type="primary",
                disabled=is_submitting,
                on_click=_begin_submission,
                kwargs={"force_duplicate": True},
                key="confirm_duplicate_btn",
            )

        # Latest submission status feedback
        if "submission_feedback" in st.session_state:
            level, msg = st.session_state["submission_feedback"]
            if level == "success":
                st.success(msg)
            elif level == "info":
                st.info(msg)
            else:
                st.error(msg)


def render_reports_dashboard_tab(store: ReportStore) -> None:
    """Render the light enterprise Civic Intelligence Dashboard."""
    all_reports = store.list_reports()

    if not all_reports:
        col_1, col_2, col_3, col_4 = st.columns(4)
        with col_1:
            render_kpi_card("Total Complaints", "0", "No records submitted yet", "blue")
        with col_2:
            render_kpi_card("Pending Complaints", "0", "Submitted or in review", "amber")
        with col_3:
            render_kpi_card("Resolved Complaints", "0", "Closed reports", "teal")
        with col_4:
            render_kpi_card("High Severity Issues", "0", "Priority attention", "red")
        st.info(
            "No complaints have been submitted yet. Submit your first civic issue "
            "report from **Report Issue** to populate real-time analytics and the map."
        )
        return

    # Real database date bounds
    parsed_dates = [
        dt.date()
        for r in all_reports
        for dt in [parse_report_datetime(r.created_at)]
        if dt is not None
    ]
    min_date = min(parsed_dates) if parsed_dates else None
    max_date = max(parsed_dates) if parsed_dates else None

    # Compact filter bar
    with st.expander("Filters (Category, Severity, Status, Date Range)", expanded=False):
        col_cat, col_sev, col_status, col_date = st.columns([1.2, 1.0, 1.0, 1.3])
        category_filter = col_cat.selectbox(
            "Issue Category",
            options=FILTER_CATEGORIES,
            format_func=lambda v: v if v == "All" else ("Other / Custom Issue" if v == "other" else v.title()),
            key="dash_category_filter",
        )
        severity_filter = col_sev.selectbox(
            "Severity",
            options=("All", "High", "Medium", "Low"),
            key="dash_severity_filter",
        )
        status_filter = col_status.selectbox(
            "Complaint Status",
            options=("All",) + REPORT_STATUSES,
            key="dash_status_filter",
        )
        start_date = None
        end_date = None
        if min_date is not None and max_date is not None:
            selected_range = col_date.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="dash_date_range_filter",
            )
            if isinstance(selected_range, tuple) and len(selected_range) == 2:
                start_date, end_date = selected_range
            elif isinstance(selected_range, tuple) and len(selected_range) == 1:
                start_date = end_date = selected_range[0]

    # Read filter values safely even when expander is collapsed
    category_filter = st.session_state.get("dash_category_filter", "All")
    severity_filter = st.session_state.get("dash_severity_filter", "All")
    status_filter = st.session_state.get("dash_status_filter", "All")

    filtered_reports = filter_reports(
        all_reports,
        status_filter=status_filter,
        category_filter=category_filter,
        severity_filter=severity_filter,
        start_date=start_date,
        end_date=end_date,
    )

    metrics = compute_dashboard_metrics(filtered_reports)
    total_n = max(1, metrics["total"])
    high_pct = round(100 * metrics["high"] / total_n) if metrics["total"] else 0
    res_pct = round(100 * metrics["resolved"] / total_n) if metrics["total"] else 0
    pend_pct = round(100 * metrics["pending"] / total_n) if metrics["total"] else 0

    # 4 Distinct Horizontal KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Complaints",
            str(metrics["total"]),
            f"Across {len(build_category_distribution(filtered_reports))} active categories",
            "blue",
        )
    with c2:
        render_kpi_card(
            "Pending Complaints",
            str(metrics["pending"]),
            f"{pend_pct}% awaiting resolution",
            "amber",
        )
    with c3:
        render_kpi_card(
            "Resolved Complaints",
            str(metrics["resolved"]),
            f"{res_pct}% resolution rate",
            "teal",
        )
    with c4:
        render_kpi_card(
            "High Severity Issues",
            str(metrics["high"]),
            f"{high_pct}% marked high priority",
            "red",
        )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

    if not filtered_reports:
        st.info("No saved civic issue reports match the selected filters.")
        return

    # Main 2-Column Analytics: Horizontal Bar + Donut Chart
    col_chart_cat, col_chart_sev = st.columns([1.25, 1.0])
    with col_chart_cat:
        with st.container(border=True):
            render_section_card_header(
                "Civic Issue Distribution",
                "Reported complaints grouped by detected or confirmed category",
            )
            cat_df = pd.DataFrame(build_category_distribution(filtered_reports))
            bars = (
                alt.Chart(cat_df)
                .mark_bar(cornerRadiusEnd=5, color="#356AE6", size=22)
                .encode(
                    x=alt.X("count:Q", title="Complaints", axis=alt.Axis(tickMinStep=1, gridColor="#E2E8F0")),
                    y=alt.Y("category:N", sort="-x", title="", axis=alt.Axis(labelLimit=200, labelColor="#334155")),
                    tooltip=[
                        alt.Tooltip("category:N", title="Category"),
                        alt.Tooltip("count:Q", title="Complaints"),
                    ],
                )
            )
            labels = bars.mark_text(align="left", dx=6, fontWeight=600, color="#101B33").encode(text="count:Q")
            st.altair_chart((bars + labels).properties(height=275), use_container_width=True)

    with col_chart_sev:
        with st.container(border=True):
            render_section_card_header(
                "Severity Distribution",
                "Breakdown across High, Medium and Low severity",
            )
            sev_df = pd.DataFrame(build_severity_distribution(filtered_reports))
            donut = (
                alt.Chart(sev_df)
                .mark_arc(innerRadius=58, outerRadius=100, padAngle=0.025)
                .encode(
                    theta=alt.Theta("count:Q"),
                    color=alt.Color(
                        "severity:N",
                        scale=alt.Scale(
                            domain=["High", "Medium", "Low"],
                            range=["#EF4444", "#F59E0B", "#13B8A6"],
                        ),
                        legend=alt.Legend(
                            title="Severity",
                            orient="bottom",
                            labelFontSize=12,
                            titleFontSize=12,
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("severity:N", title="Severity"),
                        alt.Tooltip("count:Q", title="Complaints"),
                    ],
                )
                .properties(height=275)
            )
            st.altair_chart(donut, use_container_width=True)

    # Prominent Live Civic Issue Map
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_section_card_header(
            "Live Civic Issue Map",
            "Geographic distribution of verified user-selected complaint coordinates (color-coded by severity)",
        )
        mappable = get_mappable_reports(filtered_reports)
        missing_coords_count = len(filtered_reports) - len(mappable)
        if missing_coords_count > 0:
            st.caption(
                f"{missing_coords_count} complaint(s) omitted because no valid coordinates were recorded."
            )

        if not mappable:
            st.info("No complaints with valid stored coordinates match the current filters.")
        else:
            avg_lat = sum(r.location.latitude for r in mappable) / len(mappable)
            avg_lon = sum(r.location.longitude for r in mappable) / len(mappable)
            overview_map = folium.Map(
                location=[avg_lat, avg_lon],
                zoom_start=12 if len(mappable) > 1 else 14,
                tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
                attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
            )
            for report in mappable:
                display_cat = _format_category_display(report.analysis)
                popup_html = (
                    f"<b>{report.complaint.complaint_id or report.report_code}</b><br>"
                    f"Category: {display_cat}<br>"
                    f"Severity: {report.analysis.estimated_severity}<br>"
                    f"Status: {report.status}<br>"
                    f"{report.location.address or 'No address provided'}"
                )
                folium.Marker(
                    location=[report.location.latitude, report.location.longitude],
                    popup=folium.Popup(popup_html, max_width=260),
                    tooltip=f"{display_cat} ({report.analysis.estimated_severity})",
                    icon=folium.Icon(
                        color=MARKER_COLORS.get(report.analysis.estimated_severity, "blue"),
                        icon="flag",
                    ),
                ).add_to(overview_map)

            if len(mappable) > 1:
                lats = [r.location.latitude for r in mappable]
                lons = [r.location.longitude for r in mappable]
                overview_map.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(35, 35))

            st_folium(
                overview_map,
                height=440,
                use_container_width=True,
                key="saved_reports_overview_map",
            )

    # Full-width Complaint Trends
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        col_tt, col_ts = st.columns([3, 1.2])
        with col_tt:
            render_section_card_header(
                "Complaint Trends",
                "Submission activity derived from actual database timestamps",
            )
        granularity = col_ts.radio(
            "Granularity",
            options=("Daily", "Weekly", "Monthly"),
            horizontal=True,
            label_visibility="collapsed",
            key="dash_trend_granularity",
        )
        trend_rows = build_trend_series(filtered_reports, granularity=granularity)
        if trend_rows:
            trend_df = pd.DataFrame(trend_rows)
            trend_chart = (
                alt.Chart(trend_df)
                .mark_area(
                    line={"color": "#356AE6", "strokeWidth": 2.5},
                    point={"color": "#13B8A6", "filled": True, "size": 70},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(53,106,230,0.22)", offset=0),
                            alt.GradientStop(color="rgba(53,106,230,0.02)", offset=1),
                        ],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                )
                .encode(
                    x=alt.X("period:N", title=f"{granularity} Period", axis=alt.Axis(labelColor="#475569")),
                    y=alt.Y("count:Q", title="Complaints", axis=alt.Axis(tickMinStep=1, gridColor="#E2E8F0")),
                    tooltip=[
                        alt.Tooltip("period:N", title="Period"),
                        alt.Tooltip("count:Q", title="Complaints"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(trend_chart, use_container_width=True)
        else:
            st.caption("No timestamped complaint records available.")

    # Recent Complaints Table
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_section_card_header(
            "Recent Complaints",
            "Latest submissions ordered chronologically (expand any record below to view details & export PDF)",
        )
        recent_rows = build_recent_complaints_rows(filtered_reports, limit=15)
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    st.subheader(f"Complaint Details & Management ({len(filtered_reports)})")
    for report in filtered_reports:
        _render_single_report_card(store, report)


def _render_single_report_card(store: ReportStore, report: CivicReport) -> None:
    """Render a polished expandable complaint intelligence & tracking card."""
    display_cat = _format_category_display(report.analysis)
    header = (
        f"{report.complaint.complaint_id or report.report_code}  |  "
        f"{display_cat}  |  {report.analysis.estimated_severity}  |  {report.status}"
    )
    sev_variant = {"High": "high", "Medium": "medium", "Low": "low"}.get(
        report.analysis.estimated_severity, "slate"
    )
    status_variant = {"Resolved": "low", "In Review": "medium", "Submitted": "teal"}.get(
        report.status, "slate"
    )
    with st.expander(header):
        st.markdown(
            badge_html(f"Severity: {report.analysis.estimated_severity}", sev_variant)
            + badge_html(f"Status: {report.status}", status_variant)
            + badge_html(display_cat, "slate"),
            unsafe_allow_html=True,
        )

        # Real activity timeline from stored database timestamps only
        timeline_items = [f"Submitted — `{report.created_at}`"]
        if report.updated_at and report.updated_at != report.created_at:
            timeline_items.append(
                f"Latest status update (`{report.status}`) — `{report.updated_at}`"
            )
        st.caption("Activity Timeline: " + "  →  ".join(timeline_items))

        if report.image_filename:
            st.caption(f"Evidence File: `{report.image_filename}`")

        render_complaint_preview(
            report.complaint,
            report_code=report.report_code,
            status=report.status,
            image_path=report.evidence_image_path,
        )

        st.divider()
        col_sel, col_upd, col_del = st.columns([2, 1, 1])
        current_idx = (
            REPORT_STATUSES.index(report.status)
            if report.status in REPORT_STATUSES
            else 0
        )
        new_status = col_sel.selectbox(
            "Update Status",
            options=REPORT_STATUSES,
            index=current_idx,
            key=f"status_{report.id}",
        )
        if col_upd.button("Save Status", key=f"update_{report.id}"):
            store.update_status(report.id, new_status)
            st.success(f"Updated {report.report_code} to **{new_status}**.")
            st.rerun()
        if col_del.button("Delete Report", key=f"delete_{report.id}"):
            store.delete_report(report.id)
            st.warning(f"Deleted report {report.report_code}.")
            st.rerun()


def render_documents_tab() -> None:
    """Render the Municipal PDF Document Processing tab (no embeddings/FAISS yet)."""
    st.subheader("Municipal Guideline & Regulation Processing")
    st.write(
        "Upload municipal guideline or regulation PDFs to extract, clean, and "
        "chunk text using PyMuPDF. Processed text and metadata are stored locally "
        "for upcoming Phase 4 RAG retrieval."
    )

    uploaded_pdf = st.file_uploader(
        "Upload a municipal guideline PDF",
        type=["pdf"],
        help="Upload an unencrypted text-based PDF document.",
        key="municipal_pdf_uploader",
    )

    col_chunk, col_overlap = st.columns(2)
    chunk_size = col_chunk.number_input(
        "Chunk Size (characters)",
        min_value=200,
        max_value=3000,
        value=DEFAULT_CHUNK_SIZE,
        step=100,
    )
    chunk_overlap = col_overlap.number_input(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=int(chunk_size) - 50,
        value=min(DEFAULT_CHUNK_OVERLAP, int(chunk_size) - 50),
        step=25,
    )

    ocr_ready = is_ocr_available()
    enable_ocr = st.checkbox(
        "Enable OCR fallback for scanned PDF pages (Tesseract)",
        value=ocr_ready,
        help="Automatically runs Tesseract OCR only on pages that have no selectable text.",
        key="enable_pdf_ocr",
    )
    if enable_ocr and not ocr_ready:
        st.caption(
            "⚠️ Tesseract OCR is not detected yet. Install it with `brew install tesseract` "
            "if you need to process scanned image-only PDFs."
        )

    if st.button("Process PDF Document", type="primary"):
        if uploaded_pdf is None:
            st.warning("Please upload a PDF file before clicking **Process PDF Document**.")
        else:
            doc_error: Optional[str] = None
            status_box = st.empty()
            try:
                with status_box.container():
                    with st.spinner("Extracting, cleaning, and chunking PDF text..."):
                        pdf_bytes = uploaded_pdf.getvalue()
                        processed = process_and_save_pdf(
                            pdf_bytes=pdf_bytes,
                            filename=uploaded_pdf.name,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                            enable_ocr=bool(enable_ocr),
                        )
                        st.session_state["last_processed_doc"] = processed
            except (InvalidPDFError, EmptyDocumentError, DocumentProcessingError) as exc:
                doc_error = str(exc)
            except Exception:
                doc_error = (
                    "An unexpected error occurred while processing the PDF document. "
                    "Please try another file."
                )
            finally:
                status_box.empty()

            if doc_error:
                st.error(doc_error)
            else:
                st.success(
                    f"Successfully processed **{st.session_state['last_processed_doc'].filename}** "
                    "and saved extracted text & metadata."
                )

    if "last_processed_doc" in st.session_state:
        _render_processed_doc_summary(st.session_state["last_processed_doc"])

    st.divider()
    st.subheader("Processed Municipal Documents")
    saved_docs = list_processed_documents(PROCESSED_DOCS_DIR)
    if not saved_docs:
        st.info("No municipal documents have been processed yet.")
        return

    for doc in saved_docs:
        header = (
            f"{doc.filename} | {doc.page_count} page(s) | "
            f"{doc.chunk_count} chunk(s) | Status: {doc.status}"
        )
        with st.expander(header):
            _render_processed_doc_summary(doc, show_heading=False)


def _render_processed_doc_summary(doc: ProcessedDocument, *, show_heading: bool = True) -> None:
    """Display metadata metrics, extracted text preview, and chunk preview."""
    if show_heading:
        st.divider()
        st.subheader("Processing Summary")

    col_name, col_status = st.columns([2, 1])
    col_name.metric("Document Name", doc.filename)
    col_status.metric("Processing Status", doc.status)

    col_pages, col_ocr, col_chars, col_chunks = st.columns(4)
    col_pages.metric("Pages", doc.page_count)
    col_ocr.metric("OCR Pages", doc.ocr_pages_used)
    col_chars.metric("Cleaned Characters", f"{doc.char_count:,}")
    col_chunks.metric("Chunks Created", doc.chunk_count)

    st.caption(
        f"Processed At: {doc.processed_at} | Chunk Size: {doc.chunk_size} | "
        f"Overlap: {doc.chunk_overlap} | Saved JSON: `{doc.saved_json_path}`"
    )

    preview_text = doc.cleaned_text[:1500]
    if len(doc.cleaned_text) > 1500:
        preview_text += "\n\n... (preview truncated)"
    st.text_area(
        "Extracted Text Preview",
        value=preview_text,
        height=200,
        disabled=True,
        key=f"preview_{doc.document_id}_{'top' if show_heading else 'list'}",
    )

    if doc.chunks:
        with st.expander(f"Preview Chunks (showing first {min(3, len(doc.chunks))} of {len(doc.chunks)})"):
            for chunk in doc.chunks[:3]:
                st.markdown(f"**Chunk #{chunk.chunk_id}** ({chunk.char_count} chars)")
                st.code(chunk.text, language=None)


def main() -> None:
    """Build and run the CivicSight AI Smart City Intelligence Platform."""
    configure_page()
    store = get_report_store()
    selected_page = render_sidebar(store)
    today_label = datetime.now().strftime("%B %d, %Y")

    if selected_page == "Dashboard":
        render_page_header(
            eyebrow="CivicSight AI Platform",
            title="Civic Intelligence Dashboard",
            subtitle="Monitor, analyze and manage civic issues in your community.",
            date_label=today_label,
        )
        render_reports_dashboard_tab(store)
    elif selected_page == "Report Issue":
        render_page_header(
            eyebrow="Guided Reporting Workflow",
            title="Report a Civic Issue",
            subtitle="Upload photographic evidence, pin the exact location, run AI analysis, and submit a structured complaint.",
            date_label=today_label,
        )
        has_analysis = "vision_analysis" in st.session_state
        has_draft = "draft_complaint" in st.session_state
        active_stage = 4 if has_draft else (3 if has_analysis else 0)
        render_stage_stepper(
            [
                ("1", "Upload Evidence"),
                ("2", "Describe Issue"),
                ("3", "Location"),
                ("4", "AI Analysis"),
                ("5", "Review & Submit"),
            ],
            active_index=active_stage,
        )
        render_report_issue_tab(store)
    else:
        saved_docs = list_processed_documents(PROCESSED_DOCS_DIR)
        render_page_header(
            eyebrow="RAG Knowledge Base",
            title="Municipal Documents",
            subtitle="Upload, OCR, inspect, and manage official municipal guidelines powering RAG retrieval.",
            date_label=today_label,
        )
        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        col_k1.metric("Indexed PDFs", len(saved_docs))
        col_k2.metric("Total Pages", sum(d.page_count for d in saved_docs))
        col_k3.metric("Total Chunks", f"{sum(d.chunk_count for d in saved_docs):,}")
        col_k4.metric("OCR Pages", sum(d.ocr_pages_used for d in saved_docs))
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        render_documents_tab()


if __name__ == "__main__":
    main()
