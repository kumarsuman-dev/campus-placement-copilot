# Campus Placement Copilot

> AI-powered RAG + Auto-Verified Structured Solution Assistant for campus placement preparation using SentenceTransformers, Vector Search, Google Gemini, and FastAPI.

![RAG Pipeline](https://img.shields.io/badge/RAG-Pipeline-blue) ![Vector DB](https://img.shields.io/badge/Vector_DB-Endee_%2F_Local-green) ![Gemini](https://img.shields.io/badge/LLM-Google_Gemini-orange) ![FastAPI](https://img.shields.io/badge/Backend-FastAPI-teal)

---

## Overview

**Campus Placement Copilot** is a Retrieval-Augmented Generation (RAG) web application that helps engineering students prepare for campus placements — covering company hiring processes (TCS, Infosys, Wipro, etc.), DSA patterns, CS fundamentals (DBMS, OS, CN, OOPs), HR interviews, and fresher resume optimization.

Every question generates a **verified, full-page structured solution** following a predefined backend schema (`StructuredSolution`) with:
- Executive Summary & Important Must-Know Highlights
- Multi-section Step-by-Step Breakdown
- Code / SQL / STAR Examples (when relevant)
- Complete Interview Questions & Model Answers
- Common Mistakes to Avoid & Preparation Checklist

---

## System Design

```text
Student Query (Landing Hero / Search)
│
▼
POST /ask (FastAPI Backend - port 8000)
│
├─► SentenceTransformer (all-MiniLM-L6-v2)
│   generates 384-dim query embedding
│
├─► Vector Store (Endee Server or Local NumPy Cosine Store)
│   retrieves top-K relevant context chunks
│
└─► Google Gemini (responseSchema JSON) + Auto-Verification Loop
    ├─► Generates StructuredSolution JSON
    ├─► Audits relevance, accuracy & completeness
    └─► Automatically re-searches & refines if issues are found
│
▼
Full-Page Predefined Solution Workspace (HTML/CSS/JS)
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI + Uvicorn + Pydantic v2 |
| LLM | Google Gemini (`gemini-3.5-flash` with fallback chain & optional Groq backup) |
| Embeddings | SentenceTransformers (`all-MiniLM-L6-v2`, 384-dim) |
| Vector Store | Built-in Local NumPy Cosine Store (`ENDEE_MODE=local`) or Endee Docker (`ENDEE_MODE=production`) |
| Frontend | Vanilla HTML5, CSS3, JavaScript (served directly by FastAPI or static server) |

---

## Key Features

- **Structured Gemini JSON Output:** Uses Gemini `responseSchema` to guarantee consistent, predefined sections (`title`, `category`, `difficulty`, `summary`, `important_highlights`, `sections`, `practice_questions`, `common_mistakes`, `code_or_example`, `preparation_tips`).
- **Auto-Verification & Re-Search Loop:** Automatically checks generated answers for structural completeness, accuracy, and question relevance — re-searching and refining up to 2 times if gaps are detected.
- **Full-Page Solution Workspace:** Clean landing page with popular search chips & category cards that transitions into a dedicated two-column full-page solution view.
- **Zero-Docker Local Mode:** Works out of the box with `ENDEE_MODE=local`, while supporting production Endee Vector DB via Docker.

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- Google Gemini API Key (free at [Google AI Studio](https://aistudio.google.com/apikey))
- *(Optional)* Docker Desktop if using Endee Server in `production` mode

### 1. Clone the Repository
```bash
git clone https://github.com/kumarsuman-dev/campus-placement-copilot.git
cd campus-placement-copilot
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash
ENDEE_MODE=local
MODEL_NAME=all-MiniLM-L6-v2
HOST=0.0.0.0
PORT=8000
DEBUG=False
```
*(Never commit `.env` — it is excluded by `.gitignore`.)*

### 4. Ingest Placement Knowledge Base
```bash
python scripts/quick_ingest.py
```

### 5. Run the Application
```bash
python app.py
```
Open **http://localhost:8000** in your browser (FastAPI serves both the UI and API on port `8000`).

*(Optional: If using Endee Docker Server, start `endeeio/endee-server:latest` on port `8080`, set `ENDEE_MODE=production` in `.env`, and re-run `python scripts/quick_ingest.py`.)*

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check (`{"status": "healthy"}`) |
| `POST` | `/search` | Semantic vector search returning top-K matching chunks |
| `POST` | `/ask` | RAG retrieval + Gemini structured & verified Q&A solution |

---

## Project Structure

```text
campus-placement-copilot/
├── app.py                     # FastAPI server + static frontend mount
├── backend/
│   ├── ingest.py              # Embedding generation, Endee & local vector store
│   └── search.py              # RAG search, Gemini structured JSON & auto-verifier
├── frontend/
│   ├── index.html             # Landing page & full-page solution workspace
│   ├── script.js              # API client & structured solution renderer
│   └── style.css              # Responsive UI styles
├── data/
│   └── placement_data.json    # Placement knowledge base
├── scripts/
│   ├── ingest_data.py         # CLI ingestion script
│   └── quick_ingest.py        # Quick index setup + ingestion
├── .env.example               # Environment variable template (safe placeholders)
├── .gitignore                 # Excludes .env, .venv, vector cache, logs, builds
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Security & Privacy
- API keys and local vector stores (`data/local_vectors.json`, `endee-data/`) are excluded via `.gitignore`.
- Stack traces in HTTP 500 responses are suppressed unless `DEBUG=True`.
