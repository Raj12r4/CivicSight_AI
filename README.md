# CivicSight AI

**Multimodal Civic Issue Detection, Policy Retrieval & Evidence Assistant**

CivicSight AI is an AI-powered smart-city web platform that helps citizens document urban infrastructure issues, pinpoint exact locations, cross-check municipal guidelines using Retrieval-Augmented Generation (RAG), and generate formal PDF complaint reports backed by SQLite analytics.

---

## Key Features

- **Multimodal Civic Issue Analysis (Gemini Vision):** Analyzes uploaded photographs (`JPG`, `JPEG`, `PNG`, `WEBP`) across **10 predefined civic issue categories** plus **Other / Custom Issue** detection, producing structured visual observations, safety concerns, severity estimates, and visual limitations.
- **Image–Description Consistency Validation:** Detects contradictions between citizen text and AI visual observations (e.g., describing a broken streetlight when the photo shows garbage) and gates complaint generation until the user confirms or corrects the category.
- **RAG over Municipal Guidelines (PyMuPDF + Sentence Transformers + FAISS):** Upload, OCR (via system `tesseract`), clean, chunk, and semantically index municipal PDF regulations. Retrieves top matching excerpts with source filenames, chunk IDs, and cosine similarity scores (`>= 0.45` threshold so irrelevant rules are never presented as authoritative matches).
- **Interactive Geolocation & Mapping:** One-shot browser **Use My Current Location** (`navigator.geolocation` with privacy notice), OpenStreetMap Nominatim reverse geocoding, and interactive Folium maps with manual pin adjustment. Coordinates are always kept separate from AI visual analysis.
- **Automated Municipal Complaint & PDF Export:** Generates unique complaint IDs (`CMP-YYYYMMDD-XXXXXX`), routes issues to the matching municipal department, embeds the original photograph, and exports clean branded A4 **PDF** and **TXT** reports.
- **Duplicate Submission Protection:** Client-side button lock + server-side idempotent `submission_id` (unique SQLite index) + duplicate detection via SHA-256 image hash, Haversine GPS proximity (`100 m`), and normalized description similarity.
- **Civic Intelligence Dashboard:** Light enterprise SaaS interface with deep-navy sidebar navigation, live KPI cards, horizontal category bar chart, severity donut chart, Daily/Weekly/Monthly trends, interactive **Live Civic Issue Map**, filters, and complaint activity tracking.

### Supported Issue Categories
1. Pothole
2. Garbage Accumulation
3. Road Damage
4. Broken Streetlight
5. Blocked Drainage
6. Water Leakage
7. Damaged Footpath
8. Overflowing Manhole
9. Fallen Trees
10. Damaged Traffic Signs
11. Other / Custom Issue

---

## Architecture

```mermaid
flowchart LR
    U[Citizen] --> UI[Streamlit UI<br/>app/main.py]
    UI --> V[Gemini Vision<br/>src/vision/analyzer.py]
    UI --> G[Geolocation & Map<br/>src/reports/geocoding.py]
    UI --> D[PDF & OCR Ingestion<br/>src/rag/document_processor.py]
    D --> VS[FAISS Vector Store<br/>src/rag/vector_store.py]
    V --> M[Multimodal Integrator<br/>src/multimodal/integrator.py]
    VS --> R[Semantic Retriever<br/>src/rag/retriever.py]
    R --> M
    M --> C[Complaint & PDF Generator<br/>src/reports/complaint_generator.py<br/>src/reports/pdf_exporter.py]
    C --> DB[(SQLite Reports DB<br/>src/reports/storage.py)]
    DB --> UI
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.9+ |
| Frontend & Theme | Streamlit + custom CSS (`app/styles.py`) |
| Charts & Analytics | Altair, Pandas, NumPy |
| Maps & Geolocation | Folium, `streamlit-folium`, `streamlit-js-eval`, OpenStreetMap / Nominatim |
| Multimodal AI | Google Gen AI SDK (`google-genai`) — `gemini-3.8-flash` (fallback: `gemini-3.5-flash-lite`) |
| PDF & OCR | PyMuPDF (`fitz`) + Tesseract OCR CLI (`tesseract-ocr`) |
| RAG & Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` |
| Persistence & Config | SQLite (`sqlite3`), Pydantic v2, `python-dotenv` |

---

## Screenshots

> *Add actual screenshots from your running app into `docs/screenshots/` and replace the placeholders below before sharing publicly.*

- **Civic Intelligence Dashboard:** `docs/screenshots/dashboard.png` *(placeholder)*
- **Report Issue Guided Workflow:** `docs/screenshots/report_issue.png` *(placeholder)*
- **Municipal Documents & RAG Index:** `docs/screenshots/municipal_documents.png` *(placeholder)*

---

## Project Structure

```text
CivicSight-AI/
├── .streamlit/
│   ├── config.toml              # Light SaaS theme configuration
│   └── secrets.toml.example     # Safe template for Streamlit Cloud secrets
├── app/
│   ├── config.py                # Centralized paths, models, thresholds & categories
│   ├── styles.py                # Deep-navy sidebar & white-card design system
│   └── main.py                  # Streamlit entry point (Dashboard, Report Issue, Documents)
├── src/
│   ├── vision/                  # Gemini Vision analyzer with timeout, retry & fallback
│   ├── rag/                     # PyMuPDF + OCR, chunker, FAISS vector store & retriever
│   ├── multimodal/              # Phase 5 Vision + Citizen Text + RAG reasoning engine
│   └── reports/                 # Models, geocoding, complaint generator, PDF exporter, SQLite & analytics
├── data/                        # Local runtime storage (gitignored except .gitkeep)
│   ├── documents/               # Uploaded municipal PDFs
│   ├── processed/               # Cleaned text & chunk JSON files
│   ├── vector_store/            # FAISS index & aligned metadata JSON
│   └── evidence/                # Attached report photographs
├── tests/                       # 77 unit & integration tests (offline/mocked)
├── .env.example                 # Safe template for local environment variables
├── .gitignore
├── packages.txt                 # System package manifest for Streamlit Cloud (tesseract-ocr)
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Local Installation & Usage

### 1. Clone and create a virtual environment
```bash
git clone <your-repo-url>
cd CivicSight-AI
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Install Tesseract OCR for scanned PDFs
- **macOS:** `brew install tesseract`
- **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`

### 4. Configure your Gemini API key
```bash
cp .env.example .env
```
Edit `.env` and add your real `GEMINI_API_KEY`. Never commit `.env` to Git.

### 5. Run the application
```bash
streamlit run app/main.py
```
Open `http://localhost:8501` in your browser.

### 6. Run automated tests
```bash
python -m unittest discover -s tests -v
```

---

## Deployment on Streamlit Community Cloud

1. **Create a GitHub repository** and push this project (confirm `.env`, `.streamlit/secrets.toml`, `data/*.db`, and private PDFs/evidence photos are **not** committed).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository and branch.
4. Set the **Main file path** to:
   ```text
   app/main.py
   ```
5. Open **Advanced settings → Secrets** and add (replace with your real key):
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   GEMINI_MODEL = "gemini-3.8-flash"
   GEMINI_FALLBACK_MODEL = "gemini-3.5-flash-lite"
   ```
6. Click **Deploy**. Streamlit Cloud automatically installs `requirements.txt` and `packages.txt` (`tesseract-ocr`).
7. Once deployed, test the public HTTPS URL (geolocation works natively over HTTPS).

---

## Storage & Cloud Persistence Limitations

> **Important for cloud deployments:** Streamlit Community Cloud uses an **ephemeral local filesystem**. Any data written to `data/civicsight_reports.db`, `data/evidence/`, `data/documents/`, `data/processed/`, or `data/vector_store/` will reset when the app restarts or redeploys.

- **For portfolio demos:** Local SQLite and local FAISS work out of the box with zero cost.
- **For production persistence:** Consider migrating reports to a hosted Postgres database (e.g., Supabase/Neon free tier) and uploaded photos/PDFs to object storage (e.g., S3, GCS, or Cloudflare R2). Note that paid tiers may apply at scale.
- **GitHub hygiene:** Local PDFs, evidence photos, SQLite databases, and generated FAISS indexes are intentionally excluded via `.gitignore`.

---

## Known Limitations
- **Two sequential Gemini calls per analysis:** Vision analysis and unified multimodal reasoning run sequentially; both enforce a 15s HTTP timeout, max 3 attempts with exponential backoff, and automatic fallback to `gemini-3.5-flash-lite`.
- **RAG page numbers:** Chunk metadata currently tracks `chunk_id` and character offsets rather than source PDF page numbers; citations display filename, chunk ID, and cosine similarity without fabricating page numbers.
- **Initial model download on cloud:** On a fresh cloud container, `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB) on first retrieval.
- **No license specified yet:** Add a `LICENSE` file once you choose your preferred open-source license.
