# AI Studio Turbo

A fast, lag-free, client-side **Google AI Studio** workspace engineered to stay smooth at **500k–1M+ tokens** and thousands of turns on both desktop and phone browsers.

Disclaimer: This project is completely vibe-coded by Gemini 4 Neon and is currently undergoing manual review and tests!

## Key Features
- **Lag-Free Long-Context Engine**:
  - Dynamic-height virtual scroller backed by a **Fenwick Tree (Binary Indexed Tree)** for `O(log N)` scroll lookups and height updates.
  - **Mega-Message Chunker** slices single 200k+ character turns into ~2.4 KB fence-aware virtual blocks.
  - **Bounded LRU Markdown Cache** + lightweight syntax highlighting and scrollable tables.
  - **O(1) Incremental Token Accounting** + debounced **IndexedDB** storage.
  - Built-in **Stress Lab** (`+100` / `+1,000` turns, `+500k` / `+1M` tokens, `200k-char` single turn) and live **FPS / DOM / Token HUD**.
- **AI Studio Workspace**:
  - Real left/right chat alignment with compact bubbles and inline **Thinking** toggle merged into Gemini's top bar.
  - Model-aware **Thinking** settings (`thinkingLevel` for Gemini 4/3/Gemma 4; dynamic `-1` or custom `thinkingBudget` for Gemini 2.5; `includeThoughts`).
  - Live Gemini API SSE streaming (BYOK, stored only in your browser) + live **Sync API** model fetcher + built-in zero-latency simulator.
  - **Google Drive Sync** via Google Identity Services (OAuth 2.0) + Drive API v3, supporting both native `.aistudio.json` and legacy/official Google AI Studio Drive files (`chunkedPrompt.chunks`, MakerSuite formats).
- **Phone & Tablet Compatible**:
  - `100dvh` + `visualViewport` virtual-keyboard handling, safe-area insets, GPU slide-over drawers, and iOS Safari 16px anti-zoom inputs.

## Quick Start (Local)
```powershell
python -m http.server 8000 --directory .
```
Open `http://localhost:8000`.

## Deploy on GitHub Pages (Recommended for Phone + Drive Sync)
1. Push this repository to GitHub.
2. Go to **Settings → Pages → Build and deployment** and deploy from `main` (`/ (root)`).
3. Add your `https://<username>.github.io` origin under **Google Cloud Console → Credentials → Authorized JavaScript origins** to enable Google Drive sync on desktop and mobile.

## Privacy & Security
- Zero backend server — your Gemini API key and Google OAuth Client ID are stored **only** in your browser's `localStorage`.
- No credentials or API keys are committed to this repository.
