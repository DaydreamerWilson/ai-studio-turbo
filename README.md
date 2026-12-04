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
  - Real left/right chat alignment with compact bubbles and inline **Thinking** toggle merged into chat bubbles' top bar.
  - Model-aware **Thinking** settings (`thinkingLevel` for Gemini 4/3/Gemma 4; dynamic `-1` or custom `thinkingBudget` for Gemini 2.5; `includeThoughts`).
  - Live Gemini API SSE streaming (BYOK, stored only in your browser) + live **Sync API** model fetcher + built-in zero-latency simulator.
  - **Google Drive Sync** via Google Identity Services (OAuth 2.0) + Drive API v3, supporting both native `.aistudio.json` and legacy/official Google AI Studio Drive files (`chunkedPrompt.chunks`, MakerSuite formats).
- **Ember v4 Memory (WebGPU Neural INT8 Hierarchical Context Compression)**:
  - Ships Neuronlab's **actual trained Ember v4 neural encoder** (`models/ember_v4_enc_int8.bin`, `53.6 MiB` per-row symmetric INT8, **`0.99996` cosine parity** vs FP32 `ember_v4_contrastive_d2560_g8.nemb2`) running **100% locally on desktop & mobile browsers** via universal Core WGSL 1.0 WebGPU compute shaders (2-layer `D=2560, G=8` Monarch-M2 + BPE tokenizer + CacheStorage persistence, with automatic CPU INT8 fallback).
  - Compresses 100k–1M+ token chats down to a user-configurable active budget (default `6,000 tok`) before sending to the Gemini API or simulator.
  - **Run Settings Card** (`Ember v4 Memory`): toggle on/off, one-click `Load` Ember v4 INT8 encoder (`53.6 MiB`, cached once), toggle **WebGPU acceleration**, tune Active Budget (`2k–32k`), Hot Recent Turns (`2–12`), Top-K Retrieved Scenes (`1–8`), Scene Window (`±1/±2/±4`), and Semantic Backend (`Ember v4 Neural (INT8)`, `Hybrid Fast`, `Gemini Dense + Hybrid`, or `Local CUDA GPU Bridge`).
  - **Dedicated `Ember` Inspector Tab/Modal**: 3-tab cockpit with **Overview & Payload Preview** (live compression ratio, KV-cache footprint, budget breakdown bar, exact payload inspector), **World-State Fact Ledger** (auto-extracted `EXACT` / `ENTITY` / `STATE` facts + manual Pin/Add/Delete persisted in IndexedDB), and **Memory Search** (sub-millisecond hybrid INT8 + BM25 search with one-click Jump to Turn).
  - **Optional Local CUDA GPU Bridge**: run `python .\ai-studio-turbo\ember_bridge.py` to connect `Local CUDA GPU Bridge` mode to Neuronlab's real RTX GPU `ember_v4_contrastive_d2560_g8.nemb2` encoder (~222 MiB VRAM).
- **Phone & Tablet Compatible**:
  - `100dvh` + `visualViewport` virtual-keyboard handling, safe-area insets, GPU slide-over drawers, and iOS Safari 16px anti-zoom inputs.

## Setting Up Google Drive Sync (Optional)
Google Drive sync runs entirely in your browser using Google Identity Services (no backend required). To connect your own Drive:

1. **Enable Google Drive API**: Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, go to **APIs & Services → Library**, search for **Google Drive API**, and click **Enable**.
2. **Configure Audience**: Go to **Google Auth Platform → Audience** *(or OAuth consent screen)*:
   - Set **User type** to **External** (keeps personal `@gmail.com` accounts allowed) and leave **Publishing status** on **Testing** (no Google app verification needed).
   - Under **Test users**, click **+ Add users**, add your Google email address, and click **Save**.
3. **Create a Web OAuth Client ID**: Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID** and choose **Web application**.
4. **Add Authorized JavaScript Origins** *(no trailing slash)*:
   - **Local testing**: add both `http://localhost:8000` and `http://localhost` *(Google OAuth blocks `file://` and raw IPs like `127.0.0.1` or `192.168.x.x`)*.
   - **Hosted (desktop & phone)**: add your `https://` origin (e.g., `https://your-site.github.io`).
5. **Connect in the App**: Serve the folder over HTTP (`python -m http.server 8000`) or open your HTTPS URL, click **Drive** in the top bar, paste your Client ID, and click **Connect Drive**.
   - Make sure the Google Drive permission checkbox is ticked in Google's sign-in popup.
   - Toggle on **`drive.readonly`** in the Drive modal if you also want to browse and open pre-existing legacy Google AI Studio files.

## Privacy & Security
- Zero backend server — your Gemini API key and Google OAuth Client ID are stored **only** in your browser's `localStorage`.
