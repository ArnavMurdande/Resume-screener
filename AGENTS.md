# Resume screener cloud development

Base new work on `mobile/resume-screener` and target it for review. Use Python 3.12 and Node 24. From the repo root run `bash scripts/cloud-setup.sh` with dependency access enabled during setup. Run `bash scripts/cloud-check.sh` after changes. The smoke test uses placeholder values in an isolated process. It never sends resumes or calls an external API.

Use `.venv/bin/python -m uvicorn backend.main:app` and `npm --prefix frontend run dev` for development with a test Supabase project and test Gemini keys. Set SUPABASE_URL, SUPABASE_KEY and GOOGLE_API_KEY_1 only in backend environment settings. VITE_BACKEND_URL is public. Use synthetic samples only. Keep credentials, private resumes, reports and uploads outside Git.

Use the same model and vector dimensions for indexing and retrieval. Changing GEMINI_EMBEDDING_MODEL requires rebuilding the test index. GEMINI_CHAT_MODEL selects the chat model. Never run development tests against production data.
