# Architecture Overview

## Design Principles

1. **Decoupled Monorepo:** `backend/` and `frontend/` manage their own dependencies, environment files, and dev servers, communicating exclusively over HTTP/JSON.
2. **Layered Backend:**
   - `api/` handles HTTP transport, routing, and dependency injection.
   - `schemas/` validates inputs and serializes outputs using Pydantic.
   - `services/` encapsulates business logic so routes stay thin and testable.
   - `models/` + `database/` isolate SQLite/SQLAlchemy persistence so migrating to PostgreSQL later requires minimal changes.
   - `agents/` and `tools/` are reserved for multi-step research workflows and tool integrations (search, document parsing, Ollama Qwen inference) in future milestones.
3. **Modular Frontend:**
   - `services/` centralizes `fetch` calls using `VITE_API_BASE_URL`.
   - `hooks/` wraps async API states cleanly.
   - `layouts/` and `components/` separate structural chrome from reusable widgets.
