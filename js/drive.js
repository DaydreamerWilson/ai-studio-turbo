/* ==========================================================================
   js/drive.js
   - Client-side Google Drive integration via Google Identity Services (GIS)
     OAuth 2.0 Token Client + Google Drive REST API v3
   - Saves/updates prompts in a "Google AI Studio" Drive folder
   - Opens both this app's JSON prompts and official Google AI Studio Drive files
   - Imports Drive files & Google Docs directly as context attachments
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const GIS_SCRIPT_URL = "https://accounts.google.com/gsi/client";
  const DRIVE_API = "https://www.googleapis.com/drive/v3";
  const DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3";
  const FOLDER_NAME = "Google AI Studio";
  const SCOPE_FILE = "https://www.googleapis.com/auth/drive.file";
  const SCOPE_READONLY = "https://www.googleapis.com/auth/drive.readonly";
  const AUTH_STORAGE_KEY = "aistudio_turbo_drive_session_v1";

  let gisLoadPromise = null;

  function loadGisScript() {
    if (global.google?.accounts?.oauth2) {
      return Promise.resolve();
    }
    if (gisLoadPromise) return gisLoadPromise;

    gisLoadPromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = GIS_SCRIPT_URL;
      script.async = true;
      script.defer = true;
      script.onload = () => resolve();
      script.onerror = () => {
        gisLoadPromise = null;
        reject(new Error("Could not load Google Identity Services (check internet connection)."));
      };
      document.head.appendChild(script);
    });

    return gisLoadPromise;
  }

  function sanitizeFilename(name) {
    const clean = (name || "Untitled prompt").replace(/[\\/:*?"<>|]/g, "_").trim();
    return (clean || "Untitled prompt").slice(0, 96);
  }

  /**
   * Parses either:
   *  1) This app's `.aistudio.json` export format, OR
   *  2) Official Google AI Studio Drive prompt JSON (`chunkedPrompt.chunks`).
   */
  function parsePromptPayload(rawText, fallbackTitle = "Imported prompt") {
    let data;
    try {
      data = JSON.parse(rawText);
    } catch {
      return null;
    }

    if (!data || typeof data !== "object") return null;

    const est = AIStudio.Markdown?.estimateTokensFast || ((t) => Math.ceil((t || "").length / 3.85));

    // Format A: Official Google AI Studio Drive format (`chunkedPrompt.chunks`)
    if (data.chunkedPrompt && Array.isArray(data.chunkedPrompt.chunks)) {
      const chunks = data.chunkedPrompt.chunks;
      const turns = [];
      let pendingThought = "";

      for (let i = 0; i < chunks.length; i++) {
        const c = chunks[i];
        if (!c || typeof c !== "object") continue;
        let text = typeof c.text === "string" ? c.text : "";
        if (!text && Array.isArray(c.parts)) {
          text = c.parts.map((p) => (typeof p?.text === "string" ? p.text : "")).filter(Boolean).join("\n");
        }
        if (!text) continue;
        const role = c.role === "user" ? "user" : "model";

        if (c.isThought && role === "model") {
          pendingThought += (pendingThought ? "\n" : "") + text;
          continue;
        }

        const thought = role === "model" ? pendingThought : "";
        pendingThought = "";
        const tokens = est(text) + est(thought);
        turns.push({
          id: `t_imp_${i}_${Math.random().toString(36).slice(2, 7)}`,
          role,
          content: text,
          thought,
          thoughtExpanded: false,
          collapsed: false,
          tokens,
          version: 1,
          createdAt: Date.now() + i,
          streaming: false,
        });
      }

      let sysText = "";
      if (typeof data.systemInstruction === "string") {
        sysText = data.systemInstruction;
      } else if (typeof data.systemInstruction?.text === "string") {
        sysText = data.systemInstruction.text;
      } else if (Array.isArray(data.systemInstruction?.parts)) {
        sysText = data.systemInstruction.parts.map((p) => p.text || "").join("\n");
      }

      const sysTokens = est(sysText);
      const totalTokens = sysTokens + turns.reduce((acc, t) => acc + t.tokens, 0);

      return {
        title: (data.title || fallbackTitle).replace(/\.aistudio\.json$/i, "").replace(/\.json$/i, ""),
        systemInstruction: sysText,
        systemTokens: sysTokens,
        turns,
        totalTokens,
      };
    }

    // Format A2: Gemini API / AI Studio `contents` array
    if (Array.isArray(data.contents)) {
      const turns = [];
      for (let i = 0; i < data.contents.length; i++) {
        const c = data.contents[i];
        const parts = Array.isArray(c?.parts) ? c.parts : [];
        let text = "";
        let thought = "";
        for (const p of parts) {
          if (!p || typeof p.text !== "string") continue;
          if (p.thought) thought += (thought ? "\n" : "") + p.text;
          else text += (text ? "\n" : "") + p.text;
        }
        if (!text && !thought) continue;
        turns.push({
          id: `t_imp_${i}_${Math.random().toString(36).slice(2, 7)}`,
          role: c.role === "user" ? "user" : "model",
          content: text,
          thought,
          thoughtExpanded: false,
          collapsed: false,
          tokens: est(text) + est(thought),
          version: 1,
          createdAt: Date.now() + i,
          streaming: false,
        });
      }
      const sysText =
        typeof data.systemInstruction === "string"
          ? data.systemInstruction
          : Array.isArray(data.systemInstruction?.parts)
          ? data.systemInstruction.parts.map((p) => p.text || "").join("\n")
          : "";
      const sysTokens = est(sysText);
      return {
        title: (data.title || fallbackTitle).replace(/\.aistudio\.json$/i, "").replace(/\.json$/i, ""),
        systemInstruction: sysText,
        systemTokens: sysTokens,
        turns,
        totalTokens: sysTokens + turns.reduce((acc, t) => acc + t.tokens, 0),
      };
    }

    // Format A3: Legacy MakerSuite chatPrompt / textPrompt
    const legacyMessages = data.chatPrompt?.messages || data.prompt?.messages;
    if (Array.isArray(legacyMessages)) {
      const turns = legacyMessages
        .filter((m) => m && typeof m.content === "string")
        .map((m, i) => ({
          id: `t_imp_${i}_${Math.random().toString(36).slice(2, 7)}`,
          role: m.author === "0" || m.author === "user" || m.role === "user" ? "user" : "model",
          content: m.content,
          thought: "",
          thoughtExpanded: false,
          collapsed: false,
          tokens: est(m.content),
          version: 1,
          createdAt: Date.now() + i,
          streaming: false,
        }));
      const sysText = data.chatPrompt?.context || data.prompt?.context || "";
      const sysTokens = est(sysText);
      return {
        title: (data.title || fallbackTitle).replace(/\.json$/i, ""),
        systemInstruction: sysText,
        systemTokens: sysTokens,
        turns,
        totalTokens: sysTokens + turns.reduce((acc, t) => acc + t.tokens, 0),
      };
    }

    if (typeof data.textPrompt?.value === "string") {
      const text = data.textPrompt.value;
      const tokens = est(text);
      return {
        title: (data.title || fallbackTitle).replace(/\.json$/i, ""),
        systemInstruction: "",
        systemTokens: 0,
        turns: [
          {
            id: `t_imp_0_${Math.random().toString(36).slice(2, 7)}`,
            role: "user",
            content: text,
            thought: "",
            thoughtExpanded: false,
            collapsed: false,
            tokens,
            version: 1,
            createdAt: Date.now(),
            streaming: false,
          },
        ],
        totalTokens: tokens,
      };
    }

    // Format B: Our native aistudio-turbo format
    if (Array.isArray(data.turns)) {
      const turns = data.turns.map((t, i) => {
        const content = typeof t.content === "string" ? t.content : "";
        const thought = typeof t.thought === "string" ? t.thought : "";
        return {
          id: t.id || `t_imp_${i}_${Math.random().toString(36).slice(2, 7)}`,
          role: t.role === "user" ? "user" : "model",
          content,
          thought,
          thoughtExpanded: false,
          collapsed: Boolean(t.collapsed),
          tokens: est(content) + est(thought),
          version: 1,
          createdAt: t.createdAt || Date.now() + i,
          streaming: false,
        };
      });

      const sysText = typeof data.systemInstruction === "string" ? data.systemInstruction : "";
      const sysTokens = est(sysText);
      const totalTokens = sysTokens + turns.reduce((acc, t) => acc + t.tokens, 0);

      return {
        title: (data.title || fallbackTitle).replace(/\.aistudio\.json$/i, "").replace(/\.json$/i, ""),
        systemInstruction: sysText,
        systemTokens: sysTokens,
        turns,
        totalTokens,
      };
    }

    return null;
  }

  function serializeSession(session, settings) {
    return JSON.stringify(
      {
        schema: "aistudio-turbo/v1",
        exportedAt: new Date().toISOString(),
        title: session.title || "Untitled prompt",
        systemInstruction: session.systemInstruction || "",
        runSettings: {
          model: settings?.model || "gemini-2.5-flash",
          temperature: settings?.temperature ?? 1.0,
          topP: settings?.topP ?? 0.95,
          maxOutputTokens: settings?.maxOutputTokens ?? 8192,
        },
        turns: (session.turns || []).map((t) => ({
          id: t.id,
          role: t.role,
          content: t.content,
          thought: t.thought || "",
          createdAt: t.createdAt,
        })),
      },
      null,
      2
    );
  }

  class GoogleDriveClient {
    constructor() {
      this.accessToken = null;
      this.expiresAt = 0;
      this.user = null;
      this.folderId = null;
      this.activeScope = "";
      this._restorePersistedAuth();
    }

    _restorePersistedAuth() {
      try {
        const raw = global.localStorage?.getItem(AUTH_STORAGE_KEY);
        if (!raw) return;
        const saved = JSON.parse(raw);
        if (!saved || !saved.accessToken) return;
        // Restore user hint even if token expired so reconnect is effortless
        this.user = saved.user || null;
        this.folderId = saved.folderId || null;
        this.activeScope = saved.activeScope || "";
        if (Date.now() < Number(saved.expiresAt || 0) - 15_000) {
          this.accessToken = saved.accessToken;
          this.expiresAt = Number(saved.expiresAt);
        }
      } catch {
        // Ignore storage errors
      }
    }

    _persistAuth() {
      try {
        if (!this.accessToken) {
          global.localStorage?.removeItem(AUTH_STORAGE_KEY);
          return;
        }
        global.localStorage?.setItem(
          AUTH_STORAGE_KEY,
          JSON.stringify({
            accessToken: this.accessToken,
            expiresAt: this.expiresAt,
            user: this.user,
            folderId: this.folderId,
            activeScope: this.activeScope,
          })
        );
      } catch {
        // Ignore storage errors
      }
    }

    hasExpiredSession() {
      return Boolean(!this.isConnected() && this.user?.emailAddress);
    }

    isConnected() {
      return Boolean(this.accessToken && Date.now() < this.expiresAt - 15_000);
    }

    async connect({ clientId, includeReadonly = false, promptMode = null }) {
      const trimmedId = (clientId || "").trim();
      if (!trimmedId) {
        throw new Error("Please paste your Google OAuth Client ID first.");
      }
      if (global.location?.protocol === "file:") {
        throw new Error("Google OAuth requires http://localhost or https:// (cannot run on file://).");
      }

      await loadGisScript();

      const scope = includeReadonly ? `${SCOPE_FILE} ${SCOPE_READONLY}` : SCOPE_FILE;

      const tokenResp = await new Promise((resolve, reject) => {
        try {
          const tokenClient = global.google.accounts.oauth2.initTokenClient({
            client_id: trimmedId,
            scope,
            hint: this.user?.emailAddress || undefined,
            callback: (resp) => {
              if (resp && resp.access_token) {
                resolve(resp);
              } else {
                reject(new Error(resp?.error_description || resp?.error || "Authorization cancelled."));
              }
            },
            error_callback: (err) => {
              reject(new Error(err?.message || "Google sign-in popup was closed or blocked."));
            },
          });
          const prompt = promptMode !== null ? promptMode : this.user?.emailAddress ? "" : "consent";
          tokenClient.requestAccessToken({ prompt });
        } catch (err) {
          reject(err);
        }
      });

      const grantedScopes = String(tokenResp.scope || "");
      if (!grantedScopes.includes("drive.file")) {
        throw new Error(
          "Google Drive permission was not granted. Please tick the Drive access checkbox on the Google sign-in screen."
        );
      }

      this.accessToken = tokenResp.access_token;
      this.expiresAt = Date.now() + Number(tokenResp.expires_in || 3600) * 1000;
      this.activeScope = grantedScopes || scope;
      this.folderId = null;

      try {
        await this._fetchUserInfo();
        await this.ensureStudioFolder();
        this._persistAuth();
      } catch (err) {
        this.accessToken = null;
        this.expiresAt = 0;
        this.user = null;
        this.folderId = null;
        this._persistAuth();
        throw err;
      }
      return this.user;
    }

    disconnect() {
      const token = this.accessToken;
      this.accessToken = null;
      this.expiresAt = 0;
      this.user = null;
      this.folderId = null;
      this.activeScope = "";
      this._persistAuth();
      if (token && global.google?.accounts?.oauth2?.revoke) {
        try {
          global.google.accounts.oauth2.revoke(token, () => {});
        } catch {
          // Ignore revoke errors
        }
      }
    }

    async _apiFetch(url, options = {}) {
      if (!this.isConnected()) {
        throw new Error("Google Drive session expired. Please click Connect Drive again.");
      }
      const headers = new Headers(options.headers || {});
      headers.set("Authorization", `Bearer ${this.accessToken}`);
      const res = await fetch(url, { ...options, headers });
      if (res.status === 401) {
        this.accessToken = null;
        this.expiresAt = 0;
        this._persistAuth();
        throw new Error("Google Drive token expired. Please reconnect.");
      }
      return res;
    }

    async _fetchUserInfo() {
      const res = await this._apiFetch(`${DRIVE_API}/about?fields=user(displayName,emailAddress)`);
      if (res.ok) {
        const data = await res.json();
        this.user = data.user || { displayName: "Google Account", emailAddress: "" };
      }
    }

    async _parseDriveError(res, fallbackPrefix) {
      let detail = "";
      let reason = "";
      try {
        const errJson = await res.json();
        detail = errJson?.error?.message || "";
        reason = errJson?.error?.errors?.[0]?.reason || "";
      } catch {
        // Ignore non-JSON error body
      }
      if (reason === "accessNotConfigured" || /drive api.*not been used|is disabled/i.test(detail)) {
        return "Google Drive API is disabled in your Cloud project. Enable 'Google Drive API' in Google Cloud Console → APIs & Services → Library.";
      }
      if (reason === "insufficientPermissions" || /insufficient.*permission/i.test(detail)) {
        return "Insufficient Drive permissions. Reconnect and make sure the Google Drive checkbox is ticked.";
      }
      return detail ? `${fallbackPrefix} (${res.status}): ${detail}` : `${fallbackPrefix} (${res.status}).`;
    }

    async getAllStudioFolderIds() {
      const q = `mimeType='application/vnd.google-apps.folder' and name='${FOLDER_NAME}' and trashed=false`;
      const searchUrl = `${DRIVE_API}/files?q=${encodeURIComponent(
        q
      )}&orderBy=createdTime asc&fields=files(id,name)&pageSize=10`;
      const res = await this._apiFetch(searchUrl);
      if (res.ok) {
        const data = await res.json();
        return (data.files || []).map((f) => f.id);
      }
      if (res.status === 403) {
        throw new Error(await this._parseDriveError(res, "Drive access denied"));
      }
      return [];
    }

    async ensureStudioFolder() {
      if (this.folderId) return this.folderId;

      const existingIds = await this.getAllStudioFolderIds();
      if (existingIds.length > 0) {
        this.folderId = existingIds[0];
        return this.folderId;
      }

      // Create the "Google AI Studio" folder
      const createRes = await this._apiFetch(`${DRIVE_API}/files?fields=id`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: FOLDER_NAME,
          mimeType: "application/vnd.google-apps.folder",
        }),
      });
      if (!createRes.ok) {
        throw new Error(await this._parseDriveError(createRes, "Failed to create Drive folder"));
      }
      const created = await createRes.json();
      this.folderId = created.id;
      return this.folderId;
    }

    async saveSession(session, settings) {
      const folderId = await this.ensureStudioFolder();
      const fileName = `${sanitizeFilename(session.title)}.aistudio.json`;
      const jsonContent = serializeSession(session, settings);

      const upload = async (existingFileId) => {
        const boundary = "aistudio_boundary_" + Math.random().toString(36).slice(2);
        const metadata = existingFileId
          ? { name: fileName, mimeType: "application/json" }
          : { name: fileName, mimeType: "application/json", parents: [folderId] };

        const bodyBlob = new Blob(
          [
            `--${boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n`,
            JSON.stringify(metadata),
            `\r\n--${boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n`,
            jsonContent,
            `\r\n--${boundary}--`,
          ],
          { type: `multipart/related; boundary=${boundary}` }
        );

        const endpoint = existingFileId
          ? `${DRIVE_UPLOAD_API}/files/${encodeURIComponent(existingFileId)}?uploadType=multipart&fields=id,name,modifiedTime,webViewLink`
          : `${DRIVE_UPLOAD_API}/files?uploadType=multipart&fields=id,name,modifiedTime,webViewLink`;

        return this._apiFetch(endpoint, {
          method: existingFileId ? "PATCH" : "POST",
          body: bodyBlob,
        });
      };

      let res = await upload(session.driveFileId || null);
      if ((res.status === 404 || res.status === 403) && session.driveFileId) {
        // File was deleted or created by another app (read-only under drive.file); save as a new linked copy
        res = await upload(null);
      }

      if (!res.ok) {
        const msg = await res.text().catch(() => res.statusText);
        throw new Error(`Drive save failed (${res.status}): ${msg.slice(0, 140)}`);
      }
      return res.json();
    }

    async listFiles(filterText = "") {
      await this.ensureStudioFolder();
      const folderIds = await this.getAllStudioFolderIds();
      if (this.folderId && !folderIds.includes(this.folderId)) {
        folderIds.push(this.folderId);
      }

      const hasReadonly = this.activeScope.includes("drive.readonly");
      const parentClause = folderIds.map((id) => `'${id}' in parents`).join(" or ");

      const clauses = ["trashed=false", "mimeType!='application/vnd.google-apps.folder'"];
      if (!hasReadonly) {
        if (parentClause) clauses.push(`(${parentClause})`);
      } else {
        const typeFilters = [
          "mimeType='application/vnd.google-makersuite.prompt'",
          "mimeType='application/json'",
          "mimeType='text/plain'",
          "mimeType='text/markdown'",
          "mimeType='application/vnd.google-apps.document'",
        ];
        if (parentClause) typeFilters.unshift(parentClause);
        clauses.push(`(${typeFilters.join(" or ")})`);
      }

      const trimmed = (filterText || "").trim().replace(/'/g, "\\'");
      if (trimmed) {
        clauses.push(`name contains '${trimmed}'`);
      }

      const url = `${DRIVE_API}/files?q=${encodeURIComponent(
        clauses.join(" and ")
      )}&orderBy=modifiedTime desc&pageSize=50&fields=files(id,name,mimeType,size,modifiedTime,webViewLink,parents)`;

      const res = await this._apiFetch(url);
      if (!res.ok) {
        throw new Error(await this._parseDriveError(res, "Failed to list Drive files"));
      }
      const data = await res.json();
      const folderSet = new Set(folderIds);
      return (data.files || []).map((f) => ({
        ...f,
        inStudioFolder: Array.isArray(f.parents) && f.parents.some((p) => folderSet.has(p)),
      }));
    }

    async downloadFileText(file) {
      const isGoogleDoc = file.mimeType === "application/vnd.google-apps.document";
      const url = isGoogleDoc
        ? `${DRIVE_API}/files/${encodeURIComponent(file.id)}/export?mimeType=text/plain`
        : `${DRIVE_API}/files/${encodeURIComponent(file.id)}?alt=media`;

      const res = await this._apiFetch(url);
      if (!res.ok) {
        throw new Error(`Could not download "${file.name}" (${res.status}).`);
      }
      return res.text();
    }
  }

  AIStudio.GoogleDriveClient = GoogleDriveClient;
  AIStudio.DriveFormat = {
    parsePromptPayload,
    serializeSession,
  };
})(window);
