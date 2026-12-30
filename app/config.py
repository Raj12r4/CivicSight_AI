"""Centralized configuration for CivicSight AI.

Loads environment variables from a local `.env` file (if present) without
hardcoding any secrets in the codebase.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PROCESSED_DOCS_DIR = DATA_DIR / "processed"
EVIDENCE_DIR = DATA_DIR / "evidence"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# Load environment variables from .env at the project root
load_dotenv(PROJECT_ROOT / ".env")

# Application metadata
APP_TITLE = "CivicSight AI"
APP_SUBTITLE = "Multimodal Civic Issue Detection and Evidence Assistant"

# Supported image upload formats (including iPhone HEIF/HEIC and MPO)
SUPPORTED_IMAGE_TYPES = ("jpg", "jpeg", "png", "webp", "heif", "heic", "mpo")

# Supported civic issue categories (10 predefined + custom issue detection)
ISSUE_CATEGORIES = (
    "Pothole",
    "Garbage Accumulation",
    "Road Damage",
    "Broken Streetlight",
    "Blocked Drainage",
    "Water Leakage",
    "Damaged Footpath",
    "Overflowing Manhole",
    "Fallen Trees",
    "Damaged Traffic Signs",
    "Other / Custom Issue",
)

CANONICAL_ISSUE_CATEGORIES = (
    "pothole",
    "garbage accumulation",
    "road damage",
    "broken streetlight",
    "blocked drainage",
    "water leakage",
    "damaged footpath",
    "overflowing manhole",
    "fallen trees",
    "damaged traffic signs",
    "other",
)

# API keys & model settings (loaded from environment only; never hardcoded)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
GEMINI_MAX_RETRIES = 3
GEMINI_RETRY_BASE_DELAY = 1.0  # seconds (exponential backoff: 1s, 2s)
GEMINI_REQUEST_TIMEOUT_SECONDS = 15  # per-request HTTP timeout in seconds

# Phase 3: Location map & saved reports configuration
REPORTS_DB_PATH = DATA_DIR / "civicsight_reports.db"
DEFAULT_MAP_LAT = float(os.getenv("DEFAULT_MAP_LAT", "20.5937"))
DEFAULT_MAP_LON = float(os.getenv("DEFAULT_MAP_LON", "78.9629"))
DEFAULT_MAP_ZOOM = int(os.getenv("DEFAULT_MAP_ZOOM", "5"))
REPORT_STATUSES = ("Submitted", "In Review", "Resolved")

# Phase 4: RAG Embeddings & FAISS Vector Store configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "municipal_guidelines.index"
FAISS_METADATA_PATH = VECTOR_STORE_DIR / "municipal_guidelines_metadata.json"
RAG_TOP_K = 5
RAG_MIN_RELEVANCE_SCORE = 0.45  # Cosine similarity threshold for IndexFlatIP on L2-normalized vectors
