# AI Research Assistant

A clean, modular monorepo foundation for an **AI Research Assistant** powered by **FastAPI**, **React (Vite + Tailwind CSS)**, **SQLite**, and **Ollama (local Qwen models)**.

> **Current Phase:** Core project scaffolding, configuration, SQLite initialization, health-check API, CORS setup, and a baseline dashboard UI. Agent and tool execution logic will be implemented in subsequent phases.

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (SQLite)
- **Frontend:** React.js, Vite, Tailwind CSS
- **Local LLM Runtime (Configured):** Ollama + Qwen (`qwen3:1.7b` default in `.env.example`)
- **Database:** SQLite (initial local persistence)

---

## Project Structure

```text
ai-research-assistant/
├── backend/
│   ├── app/
│   │   ├── api/         # FastAPI route handlers and router aggregation
│   │   ├── agents/      # Future AI research agent definitions (placeholder)
│   │   ├── tools/       # Future agent tools e.g. search, scraping, RAG (placeholder)
│   │   ├── services/    # Business logic & external integrations (DB, Ollama, etc.)
│   │   ├── models/      # SQLAlchemy ORM models
│   │   ├── schemas/     # Pydantic request/response schemas
│   │   ├── core/        # App configuration, settings, and security/CORS helpers
│   │   ├── database/    # SQLite engine, session management, and DB initialization
│   │   ├── utils/       # Shared backend utilities
│   │   └── main.py      # FastAPI application entrypoint
│   ├── tests/           # Pytest test suite
│   ├── requirements.txt # Python dependencies
│   └── .env.example     # Backend environment template
├── frontend/
│   ├── public/          # Static assets served verbatim
│   ├── src/
│   │   ├── components/  # Reusable UI components
│   │   ├── pages/       # Route/view-level page components
│   │   ├── layouts/     # Page layout shells (sidebar, header, main area)
│   │   ├── hooks/       # Custom React hooks
│   │   ├── services/    # HTTP clients and API service wrappers
│   │   ├── context/     # React Context providers for shared UI/app state
│   │   ├── utils/       # Frontend formatting and helper utilities
│   │   ├── App.jsx      # Root React component
│   │   └── main.jsx     # Vite/React DOM mount point
│   ├── package.json     # Node dependencies and scripts
│   ├── vite.config.js   # Vite & Tailwind CSS plugin configuration
│   └── .env.example     # Frontend environment template
├── docs/                # Architecture and technical documentation
├── README.md
└── .gitignore
```

---

## Getting Started

Backend and frontend run as independent processes.

### 1. Backend Setup (FastAPI)

```bash
cd backend
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # or: cp .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- API base URL: `http://localhost:8000`
- Interactive Swagger docs: `http://localhost:8000/docs`
- Health endpoint: `http://localhost:8000/health` and `http://localhost:8000/api/v1/health`
- Local LLM endpoints: `GET http://localhost:8000/api/llm/status` and `POST http://localhost:8000/api/llm/chat`

Run backend tests:

```bash
cd backend
pytest
```

### 2. Frontend Setup (React + Vite + Tailwind CSS)

```bash
cd frontend
npm install
copy .env.example .env   # or: cp .env.example .env
npm run dev
```

- Frontend URL: `http://localhost:5173`

---

## Documentation

See [docs/architecture.md](docs/architecture.md) for module boundaries and planned extension points.
