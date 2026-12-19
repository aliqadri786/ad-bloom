# Ad Bloom — Project Definition (Phase 1)

## Product summary
Ad Bloom turns raw product photos into ready-to-post ad creatives for social commerce sellers. A user uploads product images, adds product/pricing details, picks a style and platform, and receives an ad image plus marketing copy (headline, caption, description, hashtags, SEO keywords, CTA).

## Demo goal (Phase 1)
Show an end-to-end flow:
1. Upload 1-4 product photos (or load the demo sample).
2. Enter product name/notes, language, price/discount, style, and platform.
3. Generate an ad asynchronously.
4. Preview before/after, review/copy generated copy + SEO, download PNG, share on WhatsApp.

## Phase 1 requirements

### Functional
- [x] Health check: `GET /health`.
- [x] Async generation: `POST /api/generate` returns `job_id` immediately; work runs in background.
- [x] Job polling: `GET /api/jobs/{job_id}` returns status and outputs.
- [x] Product inputs: `product_images` (1-4, multi-angle) with backward-compatible single `file`.
- [x] Optional inputs: `reference_wear_images`, `raw_description`, logo/brand controls, custom size.
- [x] Pricing inputs: `currency` (default `PKR`), `original_price`, `discounted_price`; auto discount badge/% OFF.
- [x] Language modes: `en`, `ur`, `bilingual`.
- [x] Style/template modes: luxury, festive/seasonal, minimal, sale/bold promo, outdoor/lifestyle (plus expanded studio templates in current build).
- [x] Platform outputs: Instagram post/story (+ current build also supports portrait/feed/ecommerce/Daraz/custom sizes).
- [x] Pipeline: preprocess -> background removal/cutout -> AI analysis/copy -> compose/render -> export.
- [x] Interactive mode: `is_interactive` requests lifestyle/model image; falls back safely to studio cutout composition when unavailable.
- [x] Output payload includes: `original_url`, `cutout_url`, `ad_url`, `headline`, `professional_description`, `caption`, `hashtags`, `seo_keywords`, `cta`, `discount_badge`, `original_price`, `discounted_price`, `currency`, `error`.
- [x] Frontend studio UI: uploads, demo sample, pricing/discount preview, style/platform/language controls, generate + polling progress, before/after slider, editable copy cards, copy buttons, download, WhatsApp share.
- [x] CORS/config for local + deployable frontend/backend (`NEXT_PUBLIC_API_URL`, backend CORS envs).

### Non-functional / demo readiness
- [x] Secrets not committed: `.env` / `.env.local` ignored; sample env files provided.
- [x] Backend runs locally on port `7860`; frontend on Next.js dev server.
- [x] Dockerfile present for Hugging Face Spaces-style deployment.
- [x] Basic automated tests exist under `backend/tests`.
- [ ] `CONTEXT.md` is outdated vs current API/schema (needs refresh if used as source of truth).
- [ ] `frontend/.env.local` is currently tracked; should be untracked and kept local-only.
- [ ] End-to-end demo depends on valid AI provider key/quota; image generation may fall back when quota unavailable.
- [ ] No persistent DB/queue (in-memory jobs) — acceptable for Phase 1 demo, not production scale.

## Current implementation status (repo)

### Backend (implemented)
- FastAPI app: `backend/app/main.py`
  - `GET /health`
  - `GET /api/ai/providers`
  - `POST /api/generate` (multipart, async background job)
  - `GET /api/jobs/{job_id}`
  - `POST /api/lifestyle-image`
- Image pipeline: `preprocess.py`, `cutout.py`, `imaging.py`, `templates.py`, `validation.py`, `offers.py`, `identity.py`.
- AI layer: `backend/app/ai/*` provider pool/config/services/tracker/creative director.
- Static outputs served from `/static/outputs`.
- Tests: `backend/tests/*` (AI pool/providers, identity, imaging, offers, templates, validation).

### Frontend (implemented)
- Next.js App Router UI: `frontend/src/app/page.tsx`.
- Features present: health badge, multi-image upload, demo sample, pricing+discount calc, interactive toggle/reference uploads, style/platform/language selectors, generate/poll progress, before/after compare, copy cards, download PNG, WhatsApp share.
- Config: `frontend/.env.example`, `frontend/next.config.ts`.

### Docs/config (present)
- `README.md` (setup/API overview; mostly current).
- `CONTEXT.md` (exists but stale; does not reflect current Phase 1+ API).
- `backend/.env.example`, `frontend/.env.example`.

## Local demo runbook
```bash
# Backend
cd backend
cp .env.example .env   # set GEMINI_API_KEY
pip install -r requirements.txt
uvicorn app.main:app --reload --port 7860

# Frontend (new terminal)
cd frontend
cp .env.example .env.local
npm install
npm run dev
```
Open the frontend URL shown by Next.js, confirm "API Ready", click "Load Demo Watch Sample", then "Generate Ad".

## Known gaps / next cleanup
- Untrack `frontend/.env.local` and keep only `frontend/.env.example`.
- Update `CONTEXT.md` to match the real API and module layout.
- Add a small smoke-test script/docs for demo verification.
- Consider persistent job storage and auth/rate limits post-Phase 1.
