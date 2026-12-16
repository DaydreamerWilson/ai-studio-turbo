/* ==========================================================================
   js/store.js
   - Session state, O(1) incremental token accounting, and IndexedDB storage
   - Builds flattened virtual blocks (with mega-message chunking)
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const DB_NAME = "aistudio_turbo_db";
  const DB_VERSION = 1;
  const STORE_SESSIONS = "sessions";
  const SETTINGS_KEY = "aistudio_turbo_prefs_v1";

  const DEFAULT_SETTINGS = {
    model: "gemini-4-neon",
    contextLimit: 1048576,
    temperature: 1.0,
    topP: 0.95,
    maxOutputTokens: 8192,
    thinkingLevel: "high",
    setThinkingBudget: false,
    thinkingBudget: 4096,
    includeThoughts: true,
    structuredOutput: false,
    codeExecution: false,
    grounding: false,
    showPerfHud: true,
    chunkSize: 2400,
    overscanPx: 600,
    theme: "dark",
    apiKey: "",
    driveClientId: "",
    driveAutoSync: true,
    driveReadonly: false,
    emberEnabled: true,
    emberDelivery: "auto", // "auto" (Tool for Thinking, Native for Non-Thinking) | "tool" | "native"
    emberBudgetTokens: 6000,
    emberHotTurns: 4,
    emberTopK: 4,
    emberExpandNeighbors: 2,
    emberMode: "spark-v4-webgpu",
    emberWebGPU: true,
    emberCudaUrl: "http://127.0.0.1:8787",
  };

  function uid(prefix = "id") {
    return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  }

  class IDBStorage {
    constructor() {
      this.dbPromise = null;
    }

    open() {
      if (this.dbPromise) return this.dbPromise;
      this.dbPromise = new Promise((resolve) => {
        if (!global.indexedDB) {
          resolve(null);
          return;
        }
        try {
          const req = indexedDB.open(DB_NAME, DB_VERSION);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(STORE_SESSIONS)) {
              db.createObjectStore(STORE_SESSIONS, { keyPath: "id" });
            }
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => resolve(null);
        } catch {
          resolve(null);
        }
      });
      return this.dbPromise;
    }

    async getAllSessions() {
      const db = await this.open();
      if (!db) return [];
      return new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_SESSIONS, "readonly");
          const req = tx.objectStore(STORE_SESSIONS).getAll();
          req.onsuccess = () => resolve(req.result || []);
          req.onerror = () => resolve([]);
        } catch {
          resolve([]);
        }
      });
    }

    async putSession(session) {
      const db = await this.open();
      if (!db) return;
      return new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_SESSIONS, "readwrite");
          tx.objectStore(STORE_SESSIONS).put(session);
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch {
          resolve();
        }
      });
    }

    async deleteSession(id) {
      const db = await this.open();
      if (!db) return;
      return new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_SESSIONS, "readwrite");
          tx.objectStore(STORE_SESSIONS).delete(id);
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch {
          resolve();
        }
      });
    }
  }

  class StudioStore {
    constructor() {
      this.idb = new IDBStorage();
      this.settings = this._loadPrefs();
      this.sessions = [];
      this.activeSessionId = null;
      this._saveTimers = new Map();
    }

    _loadPrefs() {
      try {
        const raw = localStorage.getItem(SETTINGS_KEY);
        if (!raw) return { ...DEFAULT_SETTINGS };
        const merged = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
        // Auto-migrate retired Ember v5 / Spark v3.1 neural modes to Ember v7 + Spark v4
        if (merged.emberMode === "ember-v4-webgpu" || merged.emberMode === "spark-v3-webgpu") {
          merged.emberMode = "spark-v4-webgpu";
        }
        return merged;
      } catch {
        return { ...DEFAULT_SETTINGS };
      }
    }

    savePrefs() {
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
      } catch {
        // Ignore storage errors
      }
    }

    resetSettings() {
      const keepKey = this.settings.apiKey;
      const keepTheme = this.settings.theme;
      const keepClientId = this.settings.driveClientId;
      const keepCudaUrl = this.settings.emberCudaUrl;
      this.settings = {
        ...DEFAULT_SETTINGS,
        apiKey: keepKey,
        theme: keepTheme,
        driveClientId: keepClientId,
        emberCudaUrl: keepCudaUrl || DEFAULT_SETTINGS.emberCudaUrl,
      };
      this.savePrefs();
    }

    async init() {
      const saved = await this.idb.getAllSessions();
      if (saved.length > 0) {
        saved.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        this.sessions = saved;
        this.activeSessionId = saved[0].id;
      } else {
        const initial = this.createSession("Untitled prompt");
        this.activeSessionId = initial.id;
      }
    }

    createSession(title = "Untitled prompt") {
      const session = {
        id: uid("sess"),
        title,
        systemInstruction: "",
        systemTokens: 0,
        turns: [],
        totalTokens: 0,
        emberManualFacts: [],
        driveFileId: null,
        driveSyncedAt: null,
        updatedAt: Date.now(),
      };
      this.sessions.unshift(session);
      this.activeSessionId = session.id;
      this.scheduleSave(session);
      return session;
    }

    importSession(parsed, driveMeta = {}) {
      // If a session linked to this Drive file already exists, update it in place
      if (driveMeta.driveFileId) {
        const existing = this.sessions.find((s) => s.driveFileId === driveMeta.driveFileId);
        if (existing) {
          existing.title = parsed.title;
          existing.systemInstruction = parsed.systemInstruction;
          existing.systemTokens = parsed.systemTokens;
          existing.turns = parsed.turns;
          existing.totalTokens = parsed.totalTokens;
          existing.driveSyncedAt = driveMeta.driveSyncedAt || Date.now();
          existing.updatedAt = Date.now();
          this.activeSessionId = existing.id;
          this.scheduleSave(existing, { skipAutoDrive: true });
          return existing;
        }
      }

      const session = {
        id: uid("sess"),
        title: parsed.title || "Imported prompt",
        systemInstruction: parsed.systemInstruction || "",
        systemTokens: parsed.systemTokens || 0,
        turns: parsed.turns || [],
        totalTokens: parsed.totalTokens || 0,
        emberManualFacts: Array.isArray(parsed.emberManualFacts) ? parsed.emberManualFacts : [],
        driveFileId: driveMeta.driveFileId || null,
        driveSyncedAt: driveMeta.driveSyncedAt || null,
        updatedAt: Date.now(),
      };
      this.sessions.unshift(session);
      this.activeSessionId = session.id;
      this.scheduleSave(session, { skipAutoDrive: true });
      return session;
    }

    getActiveSession() {
      return this.sessions.find((s) => s.id === this.activeSessionId) || this.sessions[0];
    }

    setActiveSession(id) {
      if (this.sessions.some((s) => s.id === id)) {
        this.activeSessionId = id;
      }
      return this.getActiveSession();
    }

    async deleteSession(id) {
      const idx = this.sessions.findIndex((s) => s.id === id);
      if (idx === -1) return;
      this.sessions.splice(idx, 1);
      if (AIStudio.EmberMemory) AIStudio.EmberMemory.deleteSession(id);
      await this.idb.deleteSession(id);
      if (this.sessions.length === 0) {
        this.createSession("Untitled prompt");
      } else if (this.activeSessionId === id) {
        this.activeSessionId = this.sessions[0].id;
      }
    }

    setSystemInstruction(text) {
      const session = this.getActiveSession();
      const newTokens = AIStudio.Markdown.estimateTokensFast(text);
      const oldTokens = session.systemTokens || 0;
      session.systemInstruction = text;
      session.systemTokens = newTokens;
      session.totalTokens = Math.max(0, (session.totalTokens || 0) - oldTokens + newTokens);
      session.updatedAt = Date.now();
      this.scheduleSave(session);
    }

    addTurn(role, content, extra = {}) {
      const session = this.getActiveSession();
      const thought = extra.thought || "";
      const tokens =
        AIStudio.Markdown.estimateTokensFast(content) +
        AIStudio.Markdown.estimateTokensFast(thought);
      const turn = {
        id: uid("t"),
        role,
        content,
        thought,
        thoughtExpanded: Boolean(extra.thoughtExpanded),
        collapsed: false,
        tokens,
        version: 1,
        createdAt: Date.now(),
        streaming: Boolean(extra.streaming),
      };
      session.turns.push(turn);
      session.totalTokens = (session.totalTokens || 0) + tokens;
      session.updatedAt = Date.now();

      if (session.title === "Untitled prompt" && role === "user" && content.trim()) {
        session.title = content.trim().replace(/\s+/g, " ").slice(0, 42);
      }

      if (!extra.skipSave) {
        this.scheduleSave(session);
      }
      return turn;
    }

    addTurnsBatch(turnSpecs) {
      const session = this.getActiveSession();
      let deltaTokens = 0;
      const now = Date.now();
      for (let i = 0; i < turnSpecs.length; i++) {
        const spec = turnSpecs[i];
        const thought = spec.thought || "";
        const tokens =
          AIStudio.Markdown.estimateTokensFast(spec.content) +
          AIStudio.Markdown.estimateTokensFast(thought);
        session.turns.push({
          id: uid("t"),
          role: spec.role,
          content: spec.content,
          thought,
          thoughtExpanded: false,
          collapsed: false,
          tokens,
          version: 1,
          createdAt: now + i,
          streaming: false,
        });
        deltaTokens += tokens;
      }
      session.totalTokens = (session.totalTokens || 0) + deltaTokens;
      session.updatedAt = Date.now();
      this.scheduleSave(session);
    }

    updateTurnContent(turn, newContent, newThought) {
      const session = this.getActiveSession();
      const oldTokens = turn.tokens || 0;
      turn.content = newContent;
      if (newThought !== undefined) turn.thought = newThought;
      const newTokens =
        AIStudio.Markdown.estimateTokensFast(turn.content) +
        AIStudio.Markdown.estimateTokensFast(turn.thought);
      turn.tokens = newTokens;
      turn.version = (turn.version || 1) + 1;
      session.totalTokens = Math.max(0, (session.totalTokens || 0) - oldTokens + newTokens);
      session.updatedAt = Date.now();
      if (!turn.streaming) {
        this.scheduleSave(session);
      }
    }

    deleteTurn(turnId) {
      const session = this.getActiveSession();
      const idx = session.turns.findIndex((t) => t.id === turnId);
      if (idx === -1) return false;
      const [removed] = session.turns.splice(idx, 1);
      session.totalTokens = Math.max(0, (session.totalTokens || 0) - (removed.tokens || 0));
      session.updatedAt = Date.now();
      this.scheduleSave(session);
      return true;
    }

    truncateAfterTurn(turnId) {
      const session = this.getActiveSession();
      const idx = session.turns.findIndex((t) => t.id === turnId);
      if (idx === -1) return null;
      let removedTokens = 0;
      for (let i = idx + 1; i < session.turns.length; i++) {
        removedTokens += session.turns[i].tokens || 0;
      }
      session.turns.length = idx + 1;
      session.totalTokens = Math.max(0, (session.totalTokens || 0) - removedTokens);
      session.updatedAt = Date.now();
      this.scheduleSave(session);
      return session.turns[idx];
    }

    clearActiveSession() {
      const session = this.getActiveSession();
      session.turns = [];
      session.totalTokens = session.systemTokens || 0;
      session.updatedAt = Date.now();
      if (AIStudio.EmberMemory) AIStudio.EmberMemory.deleteSession(session.id);
      this.scheduleSave(session);
    }

    /**
     * Flattens turns into virtualized blocks. Long turns are automatically
     * chunked so even a single 200k-char turn stays ultra-smooth in the DOM.
     */
    buildVirtualBlocks(session) {
      const chunkSize = this.settings.chunkSize || 2400;
      const blocks = [];
      const turns = session.turns;

      for (let t = 0; t < turns.length; t++) {
        const turn = turns[t];
        if (turn.collapsed || turn.editing) {
          blocks.push({
            key: `${turn.id}:${turn.editing ? "editing" : "collapsed"}`,
            turn,
            turnIndex: t,
            chunkIndex: 0,
            chunkCount: 1,
            text: turn.content,
            isHead: true,
            isTail: true,
          });
          continue;
        }

        // During active streaming, keep a stable key so refreshItem updates in-place O(1)
        const isLiveStream = turn.streaming && turn.content.length < chunkSize * 4;
        const chunks = isLiveStream
          ? [turn.content]
          : AIStudio.Markdown.splitIntoChunks(turn.content, chunkSize);

        const count = chunks.length;
        const stateTag = isLiveStream
          ? "stream"
          : `v${turn.version || 1}:th${turn.thoughtExpanded ? 1 : 0}`;
        for (let c = 0; c < count; c++) {
          blocks.push({
            key: `${turn.id}:${stateTag}:c${c}`,
            turn,
            turnIndex: t,
            chunkIndex: c,
            chunkCount: count,
            text: chunks[c],
            isHead: c === 0,
            isTail: c === count - 1,
          });
        }
      }
      return blocks;
    }

    scheduleSave(session, opts = {}) {
      const existing = this._saveTimers.get(session.id);
      if (existing) clearTimeout(existing);
      const timer = setTimeout(() => {
        this._saveTimers.delete(session.id);
        this.idb.putSession(session);
      }, 450);
      this._saveTimers.set(session.id, timer);
      if (!opts.skipAutoDrive && typeof this.onSessionDirty === "function") {
        this.onSessionDirty(session);
      }
    }
  }

  AIStudio.StudioStore = StudioStore;
})(window);
