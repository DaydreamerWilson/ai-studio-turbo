/* ==========================================================================
   js/app.js
   - Main UI controller for Lag-Free Google AI Studio
   - Connects Store, VirtualList, Markdown cache, Streaming Engine,
     Large-Paste Protection, Virtualized Search, Code Modal & FPS Telemetry HUD
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});
  const { Markdown, VirtualList, StudioStore, Engine, GoogleDriveClient, DriveFormat, EmberMemory } = AIStudio;

  const $ = (id) => document.getElementById(id);

  function formatCompactNumber(n) {
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + "M";
    if (n >= 1_000) return (n / 1_000).toFixed(1) + "k";
    return String(n);
  }

  function showToast(msg) {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 2600);
  }

  async function boot() {
    const store = new StudioStore();
    await store.init();

    // Runtime UI state
    let virtualBlocks = [];
    let pendingAttachments = []; // { id, name, text, tokens }
    let activeAbort = null;
    let isStreaming = false;
    let searchMatches = []; // indices in virtualBlocks
    let searchCursor = -1;
    let activeSearchKey = null;
    let activeCodeTab = "js";

    // DOM References
    const shell = $("studio-shell");
    const viewport = $("virtual-viewport");
    const spacer = $("virtual-spacer");
    const layer = $("virtual-items-layer");
    const emptyState = $("empty-state");
    const jumpControls = $("jump-controls");
    const sessionListEl = $("session-list");
    const titleInput = $("prompt-title-input");
    const sysToggleBtn = $("sys-toggle-btn");
    const sysBody = $("sys-body");
    const sysPreview = $("sys-preview");
    const sysInput = $("system-instruction-input");
    const promptInput = $("prompt-input");
    const runBtn = $("run-btn");
    const runBtnLabel = $("run-btn-label");
    const draftTokensEl = $("draft-tokens");
    const attachStrip = $("attachment-strip");
    const scrollPosEl = $("scroll-position-indicator");

    // Settings controls
    const modelSelect = $("model-select");
    const tokenRatioEl = $("token-ratio");
    const tokenBarFill = $("token-bar-fill");
    const tempSlider = $("temp-slider");
    const tempVal = $("temp-val");
    const topPSlider = $("top-p-slider");
    const topPVal = $("top-p-val");
    const maxOutputInput = $("max-output-input");
    const thinkingModeChip = $("thinking-mode-chip");
    const thinkingLevelWrap = $("thinking-level-wrap");
    const thinkingLevelSelect = $("thinking-level-select");
    const thinkingBudgetWrap = $("thinking-budget-wrap");
    const thinkingBudgetToggle = $("thinking-budget-toggle");
    const thinkingBudgetSliderWrap = $("thinking-budget-slider-wrap");
    const thinkingBudgetSlider = $("thinking-budget-slider");
    const thinkingBudgetVal = $("thinking-budget-val");
    const thinkingDynamicHint = $("thinking-dynamic-hint");
    const includeThoughtsToggle = $("include-thoughts-toggle");
    const toolStructured = $("tool-structured");
    const toolCodeExec = $("tool-code-exec");
    const toolGrounding = $("tool-grounding");
    const perfHudToggle = $("perf-hud-toggle");
    const chunkSizeSelect = $("chunk-size-select");
    const overscanSlider = $("overscan-slider");
    const overscanVal = $("overscan-val");
    const apiKeyInput = $("api-key-input");
    const engineModePill = $("engine-mode-pill");

    // Ember Memory controls
    const emberBtn = $("ember-btn");
    const emberBtnLabel = $("ember-btn-label");
    const emberCardTitle = $("ember-card-title");
    const emberModalTitle = $("ember-modal-title");
    const emberEnabledToggle = $("ember-enabled-toggle");
    const emberStatusChip = $("ember-status-chip");
    const emberSettingsBody = $("ember-settings-body");
    const emberBudgetSlider = $("ember-budget-slider");
    const emberBudgetVal = $("ember-budget-val");
    const emberHotSlider = $("ember-hot-slider");
    const emberHotVal = $("ember-hot-val");
    const emberTopkSlider = $("ember-topk-slider");
    const emberTopkVal = $("ember-topk-val");
    const emberExpandSelect = $("ember-expand-select");
    const emberDeliverySelect = $("ember-delivery-select");
    const emberModeSelect = $("ember-mode-select");
    const emberNeuralBox = $("ember-neural-box");
    const emberNeuralStatus = $("ember-neural-status");
    const emberNeuralTrack = $("ember-neural-track");
    const emberNeuralFill = $("ember-neural-fill");
    const emberLoadNeuralBtn = $("ember-load-neural-btn");
    const emberWebgpuToggle = $("ember-webgpu-toggle");
    const emberWebgpuChip = $("ember-webgpu-chip");
    const emberCudaUrlWrap = $("ember-cuda-url-wrap");
    const emberCudaUrlInput = $("ember-cuda-url-input");
    const emberMiniStats = $("ember-mini-stats");
    const emberModal = $("ember-modal");
    const emberModalBadge = $("ember-modal-badge");
    const emberLedgerTabCount = $("ember-ledger-tab-count");
    let activeEmberTab = "overview";
    let activeFactCat = "ALL";
    let emberRefreshTimer = null;
    let emberLedgerFilterTimer = null;
    let emberLedgerShowAll = false;
    let emberPreviewSeq = 0;
    let emberManualIndexAbort = null;
    let emberSearchAbort = null;
    let emberSearchSeq = 0;
    let emberNeuralLoadFailed = false;
    let emberLastSearchKey = "";

    // HUD elements
    const perfHud = $("perf-hud");
    const hudFps = $("hud-fps");
    const fpsDot = $("fps-dot");
    const hudMounted = $("hud-mounted");
    const hudTotalBlocks = $("hud-total-blocks");
    const hudTokens = $("hud-tokens");

    // Search drawer
    const searchDrawer = $("search-drawer");
    const searchInput = $("search-input");
    const searchCount = $("search-count");

    /* ----------------------------------------------------------------------
       Virtual List Renderer
       ---------------------------------------------------------------------- */
    function estimateBlockHeight(block) {
      if (block.turn.collapsed) return 46;
      if (block.turn.editing) return 150;
      const chars = (block.text || "").length;
      const lines = Math.max(1, Math.ceil(chars / 82));
      const base = block.isHead ? (block.turn.role === "user" ? 22 : 42) : 10;
      const thoughtExtra = block.isHead && block.turn.thought && block.turn.thoughtExpanded ? 120 : 0;
      return Math.min(2000, base + thoughtExtra + lines * 20);
    }

    function buildTurnCardInnerHtml(block) {
      const { turn, chunkIndex, chunkCount, isHead, isTail } = block;
      const isUser = turn.role === "user";

      let html = "";

      if (isHead && isUser) {
        const chunkBadge =
          chunkCount > 1
            ? `<span class="chunk-pill" title="Auto-chunked for 60 FPS virtualization">${chunkCount} slices</span>`
            : "";

        html += `
          <div class="user-floating-bar">
            <span class="turn-meta">${formatCompactNumber(turn.tokens)} tok</span>
            ${chunkBadge}
            <button type="button" class="turn-action-btn" data-action="copy" data-turn-id="${turn.id}">Copy</button>
            <button type="button" class="turn-action-btn" data-action="edit" data-turn-id="${turn.id}">Edit</button>
            <button type="button" class="turn-action-btn" data-action="rerun" data-turn-id="${turn.id}">Rerun</button>
            <button type="button" class="turn-action-btn" data-action="collapse" data-turn-id="${turn.id}">${turn.collapsed ? "Expand" : "Collapse"}</button>
            <button type="button" class="turn-action-btn danger" data-action="delete" data-turn-id="${turn.id}">Delete</button>
          </div>
        `;
      } else if (isHead && !isUser) {
        const chunkBadge =
          chunkCount > 1
            ? `<span class="chunk-pill" title="Auto-chunked for 60 FPS virtualization">${chunkCount} slices</span>`
            : "";

        const thoughtBtn = turn.thought
          ? `<button type="button" class="thought-inline-btn" data-action="toggle-thought" data-turn-id="${turn.id}" title="Toggle thinking trace">
               <span>Thoughts (${formatCompactNumber(Markdown.estimateTokensFast(turn.thought))} tok)</span>
               <span>${turn.thoughtExpanded ? "&#9662;" : "&#9656;"}</span>
             </button>`
          : "";

        html += `
          <div class="turn-header">
            <div class="turn-role-group">
              <span class="role-dot model"></span>
              <span class="role-name">Gemini</span>
              ${thoughtBtn}
              <span class="turn-meta">${formatCompactNumber(turn.tokens)} tok</span>
              ${chunkBadge}
            </div>
            <div class="turn-actions">
              <button type="button" class="turn-action-btn" data-action="copy" data-turn-id="${turn.id}">Copy</button>
              <button type="button" class="turn-action-btn" data-action="edit" data-turn-id="${turn.id}">Edit</button>
              <button type="button" class="turn-action-btn" data-action="collapse" data-turn-id="${turn.id}">${turn.collapsed ? "Expand" : "Collapse"}</button>
              <button type="button" class="turn-action-btn danger" data-action="delete" data-turn-id="${turn.id}">Delete</button>
            </div>
          </div>
        `;
      }

      if (turn.collapsed) {
        const preview = Markdown.escapeHtml((turn.content || "").replace(/\s+/g, " ").slice(0, 140));
        html += `<div class="collapsed-preview">Collapsed (${formatCompactNumber(turn.tokens)} tok) — ${preview}…</div>`;
        return html;
      }

      if (turn.editing && isHead) {
        html += `
          <textarea class="turn-edit-area" data-edit-area="${turn.id}">${Markdown.escapeHtml(turn.content)}</textarea>
          <div class="turn-edit-controls">
            <button type="button" class="toolbar-btn" data-action="save-edit" data-turn-id="${turn.id}">Save</button>
            <button type="button" class="toolbar-btn" data-action="cancel-edit" data-turn-id="${turn.id}">Cancel</button>
          </div>
        `;
        return html;
      }

      if (isHead && !isUser && turn.thought && turn.thoughtExpanded) {
        html += `<div class="thought-drawer">${Markdown.escapeHtml(turn.thought)}</div>`;
      }

      const cacheKey = turn.streaming ? null : `${turn.id}:v${turn.version}:c${chunkIndex}`;
      const rendered = Markdown.render(block.text, cacheKey);
      const cursor = turn.streaming && isTail ? '<span class="streaming-cursor"></span>' : "";
      html += `<div class="md-body">${rendered}${cursor}</div>`;

      return html;
    }

    function renderVirtualBlock(block) {
      const wrapper = document.createElement("div");
      wrapper.className = "v-item";
      if (!block.isHead) wrapper.classList.add("chunk-continuation");
      if (block.isTail && block.chunkCount > 1) wrapper.classList.add("chunk-last");

      const card = document.createElement("article");
      card.className = `turn-card role-${block.turn.role}`;
      if (block.turn.editing) card.classList.add("is-editing");
      if (block.chunkCount > 1) {
        if (block.isHead) card.classList.add("is-chunk-head");
        else if (block.isTail) card.classList.add("is-chunk-tail");
        else card.classList.add("is-chunk-mid");
      }
      if (activeSearchKey && activeSearchKey === block.key) {
        card.classList.add("search-hit");
      }

      card.innerHTML = buildTurnCardInnerHtml(block);
      wrapper.appendChild(card);
      return wrapper;
    }

    function updateVirtualBlockInPlace(el, block) {
      const card = el.firstElementChild;
      if (!card) return;
      card.innerHTML = buildTurnCardInnerHtml(block);
    }

    const vList = new VirtualList({
      viewport,
      spacer,
      layer,
      overscanPx: store.settings.overscanPx,
      estimateHeight: estimateBlockHeight,
      renderItem: renderVirtualBlock,
      updateItem: updateVirtualBlockInPlace,
      onVisibleChange: ({ start, end, mountedCount, totalCount }) => {
        hudMounted.textContent = String(mountedCount);
        hudTotalBlocks.textContent = String(totalCount);

        const session = store.getActiveSession();
        const totalTurns = session ? session.turns.length : 0;
        if (totalCount > 0 && virtualBlocks[end]) {
          const curTurn = virtualBlocks[end].turnIndex + 1;
          scrollPosEl.textContent = `Turn ${curTurn} / ${totalTurns} (${totalCount.toLocaleString()} blocks)`;
        } else {
          scrollPosEl.textContent = `Turn 0 / 0`;
        }

        const showJump = totalCount > 0 && !vList.isNearBottom(160);
        jumpControls.hidden = !showJump;
      },
    });

    /* ----------------------------------------------------------------------
       Sync UI & State
       ---------------------------------------------------------------------- */
    function updateTokenDisplays() {
      const session = store.getActiveSession();
      const total = session ? session.totalTokens || 0 : 0;
      const limit = store.settings.contextLimit || 1048576;
      const pct = Math.min(100, (total / limit) * 100);

      hudTokens.textContent = formatCompactNumber(total);
      tokenRatioEl.textContent = `${total.toLocaleString()} / ${limit.toLocaleString()}`;
      tokenBarFill.style.width = `${pct.toFixed(2)}%`;
      tokenBarFill.classList.toggle("high", pct >= 70 && pct < 92);
      tokenBarFill.classList.toggle("critical", pct >= 92);
    }

    function updateDraftTokens() {
      let tok = Markdown.estimateTokensFast(promptInput.value);
      for (const a of pendingAttachments) tok += a.tokens;
      draftTokensEl.textContent = `${formatCompactNumber(tok)} tok`;
    }

    function renderSessionList() {
      const activeId = store.activeSessionId;
      sessionListEl.innerHTML = store.sessions
        .map((s) => {
          const activeClass = s.id === activeId ? "active" : "";
          const title = Markdown.escapeHtml(s.title || "Untitled prompt");
          const driveDot = s.driveFileId
            ? '<span class="session-drive-dot" title="Linked to Google Drive"></span>'
            : "";
          const sub = `${driveDot}${s.turns.length} turns · ${formatCompactNumber(s.totalTokens || 0)} tok`;
          return `
            <li class="session-item ${activeClass}" data-session-id="${s.id}">
              <div class="session-item-meta">
                <div class="session-item-title">${title}</div>
                <div class="session-item-sub">${sub}</div>
              </div>
              <button type="button" class="session-del-btn" data-del-session="${s.id}" title="Delete prompt">&times;</button>
            </li>
          `;
        })
        .join("");
    }

    function syncWorkspace(opts = {}) {
      const session = store.getActiveSession();
      titleInput.value = session.title || "Untitled prompt";
      sysInput.value = session.systemInstruction || "";
      sysPreview.textContent = session.systemInstruction
        ? session.systemInstruction.replace(/\s+/g, " ").slice(0, 90)
        : "Optional tone and style instructions for the model";

      virtualBlocks = store.buildVirtualBlocks(session);

      const isEmpty = virtualBlocks.length === 0;
      emptyState.hidden = !isEmpty;
      spacer.hidden = isEmpty;

      vList.setItems(virtualBlocks, opts);
      updateTokenDisplays();
      renderSessionList();
      scheduleEmberStatsRefresh();
      if (EmberMemory && store.settings.emberEnabled) {
        EmberMemory.hydrateSessionFromCache?.(session).then(() => {
          updateEmberEncodingProgressUI();
          if (getActiveNeuralInfo()?.runtime?.loaded) {
            EmberMemory.scheduleBackgroundNeuralIndex(session, store.settings);
          }
        });
      }
    }

    function syncSettingsUI() {
      const s = store.settings;
      document.documentElement.setAttribute("data-theme", s.theme);
      $("theme-toggle-label").textContent = s.theme === "dark" ? "Light mode" : "Dark mode";
      const themeMeta = $("meta-theme-color");
      if (themeMeta) {
        themeMeta.setAttribute("content", s.theme === "dark" ? "#131314" : "#f8fafd");
      }

      if (!Array.from(modelSelect.options).some((o) => o.value === s.model)) {
        const opt = document.createElement("option");
        opt.value = s.model;
        opt.dataset.limit = String(s.contextLimit || 1048576);
        opt.textContent = s.model;
        modelSelect.prepend(opt);
      }
      modelSelect.value = s.model;
      tempSlider.value = String(s.temperature);
      tempVal.textContent = Number(s.temperature).toFixed(2);
      topPSlider.value = String(s.topP);
      topPVal.textContent = Number(s.topP).toFixed(2);
      maxOutputInput.value = String(s.maxOutputTokens);

      const budgetMode = Engine.usesThinkingBudget(s.model);
      thinkingModeChip.textContent = budgetMode ? "Budget (2.5)" : "Level";
      thinkingLevelWrap.hidden = budgetMode;
      thinkingBudgetWrap.hidden = !budgetMode;
      thinkingLevelSelect.value = s.thinkingLevel || "high";
      thinkingBudgetToggle.checked = Boolean(s.setThinkingBudget);
      thinkingBudgetSliderWrap.hidden = !s.setThinkingBudget;
      thinkingDynamicHint.hidden = Boolean(s.setThinkingBudget);
      thinkingBudgetSlider.value = String(s.thinkingBudget);
      thinkingBudgetVal.textContent = s.thinkingBudget === 0 ? "0 (Off)" : String(s.thinkingBudget);
      includeThoughtsToggle.checked = Boolean(s.includeThoughts);
      toolStructured.checked = s.structuredOutput;
      toolCodeExec.checked = s.codeExecution;
      toolGrounding.checked = s.grounding;
      perfHudToggle.checked = s.showPerfHud;
      perfHud.hidden = !s.showPerfHud;
      chunkSizeSelect.value = String(s.chunkSize);
      overscanSlider.value = String(s.overscanPx);
      overscanVal.textContent = `${s.overscanPx}px`;
      apiKeyInput.value = s.apiKey || "";

      const hasKey = Boolean((s.apiKey || "").trim());
      engineModePill.textContent = hasKey ? "Live Gemini API" : "Local Simulator";
      engineModePill.classList.toggle("live", hasKey);

      // Sync Ember Memory settings & dynamic version branding
      const emberOn = Boolean(s.emberEnabled);
      const emberBrand = getEmberBrandLabel(s.emberMode);
      const effDelivery = EmberMemory ? EmberMemory.resolveDeliveryMode(s) : "native";
      const deliveryChip = effDelivery === "tool" ? "Active · Tool" : "Active · Native";
      if (emberCardTitle) emberCardTitle.textContent = emberBrand;
      if (emberModalTitle) emberModalTitle.textContent = `${emberBrand} Memory`;
      emberBtn.title = `${emberBrand} Memory Inspector — Concept Pages, Fact Ledger & Live Search`;
      emberEnabledToggle.checked = emberOn;
      emberStatusChip.textContent = emberOn ? deliveryChip : "Off";
      emberStatusChip.classList.toggle("active", emberOn);
      emberModalBadge.textContent = emberOn ? deliveryChip : "Off";
      emberModalBadge.classList.toggle("active", emberOn);
      emberSettingsBody.classList.toggle("disabled", !emberOn);
      emberBtn.classList.toggle("active", emberOn);
      if (emberDeliverySelect) emberDeliverySelect.value = s.emberDelivery || "auto";
      emberBudgetSlider.value = String(s.emberBudgetTokens || 6000);
      emberBudgetVal.textContent = `${Number(s.emberBudgetTokens || 6000).toLocaleString()} tok`;
      emberHotSlider.value = String(s.emberHotTurns || 4);
      emberHotVal.textContent = String(s.emberHotTurns || 4);
      emberTopkSlider.value = String(s.emberTopK || 4);
      emberTopkVal.textContent = String(s.emberTopK || 4);
      emberExpandSelect.value = String(s.emberExpandNeighbors ?? 2);
      emberModeSelect.value = s.emberMode || "spark-v4-webgpu";
      emberWebgpuToggle.checked = s.emberWebGPU !== false;
      emberCudaUrlInput.value = s.emberCudaUrl || "http://127.0.0.1:8787";
      emberCudaUrlWrap.hidden = emberModeSelect.value !== "local-cuda";
      const isNeuralMode = emberModeSelect.value === "spark-v4-webgpu";
      if (emberNeuralBox) emberNeuralBox.hidden = !isNeuralMode;
      updateEmberWebGPUChip();
      updateEmberNeuralUI();

      updateTokenDisplays();
      scheduleEmberStatsRefresh();
    }

    /* ----------------------------------------------------------------------
       Attachments & Large Paste Protection
       ---------------------------------------------------------------------- */
    function renderAttachments() {
      if (pendingAttachments.length === 0) {
        attachStrip.hidden = true;
        attachStrip.innerHTML = "";
        updateDraftTokens();
        return;
      }
      attachStrip.hidden = false;
      attachStrip.innerHTML = pendingAttachments
        .map(
          (a) => `
          <span class="attach-chip">
            <span>${Markdown.escapeHtml(a.name)} (${formatCompactNumber(a.tokens)} tok)</span>
            <button type="button" data-remove-attach="${a.id}" aria-label="Remove">&times;</button>
          </span>
        `
        )
        .join("");
      updateDraftTokens();
    }

    promptInput.addEventListener("paste", (e) => {
      const text = e.clipboardData?.getData("text/plain") || "";
      if (text.length > 25000) {
        e.preventDefault();
        const kb = (text.length / 1024).toFixed(1);
        pendingAttachments.push({
          id: "att_" + Math.random().toString(36).slice(2, 8),
          name: `Pasted text (${kb} KB)`,
          text,
          tokens: Markdown.estimateTokensFast(text),
        });
        renderAttachments();
        showToast(`Large paste (${kb} KB) attached without freezing editor`);
      }
    });

    $("file-attach-input").addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      for (const file of files) {
        const text = await file.text();
        pendingAttachments.push({
          id: "att_" + Math.random().toString(36).slice(2, 8),
          name: file.name,
          text: `\`\`\`\n// File: ${file.name}\n${text}\n\`\`\``,
          tokens: Markdown.estimateTokensFast(text),
        });
      }
      e.target.value = "";
      renderAttachments();
    });

    attachStrip.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-remove-attach]");
      if (!btn) return;
      const id = btn.dataset.removeAttach;
      pendingAttachments = pendingAttachments.filter((a) => a.id !== id);
      renderAttachments();
    });

    /* ----------------------------------------------------------------------
       Prompt Submission & RAF-Coalesced Streaming
       ---------------------------------------------------------------------- */
    function setStreamingUI(active) {
      isStreaming = active;
      if (EmberMemory && typeof EmberMemory.setStreamingBusy === "function") {
        EmberMemory.setStreamingBusy(active);
      }
      runBtn.classList.toggle("stop", active);
      runBtnLabel.textContent = active ? "Stop" : "Run";
    }

    async function runGeneration(skipAddingUserTurn = false) {
      if (isStreaming) {
        activeAbort?.abort();
        return;
      }

      if (!skipAddingUserTurn) {
        const parts = [];
        if (promptInput.value.trim()) parts.push(promptInput.value.trim());
        for (const a of pendingAttachments) parts.push(a.text);
        const fullPrompt = parts.join("\n\n");
        if (!fullPrompt) return;

        store.addTurn("user", fullPrompt);
        promptInput.value = "";
        promptInput.style.height = "auto";
        pendingAttachments = [];
        renderAttachments();
      }

      const modelTurn = store.addTurn("model", "", {
        streaming: true,
        thoughtExpanded: false,
        skipSave: true,
      });

      activeAbort = new AbortController();
      setStreamingUI(true);
      syncWorkspace({ scrollToBottom: true });

      const streamBlockIdx = virtualBlocks.length - 1;

      let pendingFrame = null;
      let latestPayload = null;

      const flushFrame = () => {
        pendingFrame = null;
        if (!latestPayload) return;
        store.updateTurnContent(modelTurn, latestPayload.content, latestPayload.thought);
        if (virtualBlocks[streamBlockIdx]) {
          virtualBlocks[streamBlockIdx].text = modelTurn.content;
          vList.refreshItem(streamBlockIdx);
        }
        updateTokenDisplays();
      };

      try {
        await Engine.streamResponse({
          session: store.getActiveSession(),
          settings: store.settings,
          signal: activeAbort.signal,
          onEmberMeta: (meta) => {
            renderEmberStatsFromMeta(meta);
          },
          onUpdate: (payload) => {
            latestPayload = payload;
            if (!pendingFrame) {
              pendingFrame = requestAnimationFrame(flushFrame);
            }
          },
        });
      } catch (err) {
        if (err.name !== "AbortError") {
          const errMsg = `\n\n> **Error**: ${err.message || "Request failed."}`;
          latestPayload = {
            thought: modelTurn.thought,
            content: (modelTurn.content || "") + errMsg,
          };
        }
      } finally {
        if (pendingFrame) cancelAnimationFrame(pendingFrame);
        if (latestPayload) {
          store.updateTurnContent(modelTurn, latestPayload.content, latestPayload.thought);
        }
        modelTurn.streaming = false;
        setStreamingUI(false);
        activeAbort = null;
        store.scheduleSave(store.getActiveSession());
        syncWorkspace({ preserveStickiness: true });
        if (EmberMemory && store.settings.emberEnabled && emberModal.hidden) {
          EmberMemory.scheduleBackgroundNeuralIndex(store.getActiveSession(), store.settings);
        }
      }
    }

    /* ----------------------------------------------------------------------
       Stress Test Injection
       ---------------------------------------------------------------------- */
    function runStressTest(mode) {
      if (isStreaming) activeAbort?.abort();
      const t0 = performance.now();
      const generated = Engine.generateStressTurns(mode);
      store.addTurnsBatch(generated);
      syncWorkspace({ scrollToBottom: true });
      const elapsed = (performance.now() - t0).toFixed(1);
      const session = store.getActiveSession();
      showToast(
        `Injected ${generated.length.toLocaleString()} turns in ${elapsed}ms — Total: ${formatCompactNumber(
          session.totalTokens
        )} tok (${virtualBlocks.length.toLocaleString()} virtual blocks)`
      );
    }

    /* ----------------------------------------------------------------------
       Delegated Click Handlers (Zero Per-Row Listener Overhead)
       ---------------------------------------------------------------------- */
    layer.addEventListener("click", (e) => {
      // Copy code block inside markdown
      const copyCodeBtn = e.target.closest("[data-copy-code]");
      if (copyCodeBtn) {
        const codeEl = copyCodeBtn.closest(".code-block")?.querySelector("pre code");
        if (codeEl) {
          navigator.clipboard?.writeText(codeEl.textContent || "");
          copyCodeBtn.textContent = "Copied!";
          setTimeout(() => (copyCodeBtn.textContent = "Copy"), 1200);
        }
        return;
      }

      const actionBtn = e.target.closest("[data-action]");
      if (!actionBtn) return;

      const action = actionBtn.dataset.action;
      const turnId = actionBtn.dataset.turnId;
      const session = store.getActiveSession();
      const turn = session.turns.find((t) => t.id === turnId);
      if (!turn) return;

      if (action === "copy") {
        navigator.clipboard?.writeText(turn.content || "");
        showToast("Turn copied to clipboard");
      } else if (action === "collapse") {
        turn.collapsed = !turn.collapsed;
        syncWorkspace();
      } else if (action === "toggle-thought") {
        turn.thoughtExpanded = !turn.thoughtExpanded;
        syncWorkspace();
      } else if (action === "edit") {
        turn.editing = true;
        turn.collapsed = false;
        syncWorkspace();
      } else if (action === "cancel-edit") {
        turn.editing = false;
        syncWorkspace();
      } else if (action === "save-edit") {
        const area = layer.querySelector(`[data-edit-area="${turnId}"]`);
        if (area) {
          store.updateTurnContent(turn, area.value);
        }
        turn.editing = false;
        syncWorkspace();
      } else if (action === "delete") {
        store.deleteTurn(turnId);
        syncWorkspace();
      } else if (action === "rerun") {
        store.truncateAfterTurn(turnId);
        syncWorkspace();
        runGeneration(true);
      }
    });

    /* ----------------------------------------------------------------------
       Instant Non-Blocking Search across Virtual Blocks
       ---------------------------------------------------------------------- */
    function runSearch(query) {
      const q = query.trim().toLowerCase();
      searchMatches = [];
      searchCursor = -1;
      activeSearchKey = null;

      if (!q) {
        searchCount.textContent = "0 matches";
        vList.render();
        return;
      }

      for (let i = 0; i < virtualBlocks.length; i++) {
        if ((virtualBlocks[i].text || "").toLowerCase().includes(q)) {
          searchMatches.push(i);
        }
      }

      if (searchMatches.length > 0) {
        searchCursor = 0;
        jumpToSearchMatch(0);
      } else {
        searchCount.textContent = "0 matches";
        vList.render();
      }
    }

    function jumpToSearchMatch(cursorIdx) {
      if (searchMatches.length === 0) return;
      searchCursor = (cursorIdx + searchMatches.length) % searchMatches.length;
      const blockIdx = searchMatches[searchCursor];
      activeSearchKey = virtualBlocks[blockIdx].key;
      searchCount.textContent = `${searchCursor + 1} / ${searchMatches.length}`;
      vList.scrollToIndex(blockIdx, "center");

      // Refresh highlight class on mounted nodes
      for (const [key, entry] of vList.mounted.entries()) {
        entry.el.firstElementChild?.classList.toggle("search-hit", key === activeSearchKey);
      }
    }

    /* ----------------------------------------------------------------------
       Get Code Modal
       ---------------------------------------------------------------------- */
    function buildCodeSnippet(lang) {
      const session = store.getActiveSession();
      const s = store.settings;
      const tc = Engine.buildThinkingConfig(s);
      const lastUser = [...session.turns].reverse().find((t) => t.role === "user");
      const samplePrompt = (lastUser?.content || "Explain virtualized rendering in 3 bullet points.").slice(0, 180);

      if (lang === "python") {
        const pyThinkParts = [];
        if (tc.thinkingLevel) pyThinkParts.push(`thinking_level=${JSON.stringify(tc.thinkingLevel.toLowerCase())}`);
        if (tc.thinkingBudget !== undefined) pyThinkParts.push(`thinking_budget=${tc.thinkingBudget}`);
        if (tc.includeThoughts) pyThinkParts.push(`include_thoughts=True`);

        return `from google import genai
from google.genai import types

client = genai.Client()

response = client.models.generate_content_stream(
    model="${s.model}",
    contents=${JSON.stringify(samplePrompt)},
    config=types.GenerateContentConfig(
        temperature=${s.temperature},
        top_p=${s.topP},
        max_output_tokens=${s.maxOutputTokens},
        thinking_config=types.ThinkingConfig(${pyThinkParts.join(", ")}),${
          session.systemInstruction
            ? `\n        system_instruction=${JSON.stringify(session.systemInstruction)},`
            : ""
        }
    ),
)

for chunk in response:
    print(chunk.text, end="")`;
      }

      if (lang === "curl") {
        return `curl "https://generativelanguage.googleapis.com/v1beta/models/${s.model}:streamGenerateContent?alt=sse&key=$GEMINI_API_KEY" \\
  -H "Content-Type: application/json" \\
  -X POST \\
  -d '{
    "contents": [{"role": "user", "parts": [{"text": ${JSON.stringify(samplePrompt)}}]}],
    "generationConfig": {
      "temperature": ${s.temperature},
      "topP": ${s.topP},
      "maxOutputTokens": ${s.maxOutputTokens},
      "thinkingConfig": ${JSON.stringify(tc)}
    }
  }'`;
      }

      return `import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const response = await ai.models.generateContentStream({
  model: "${s.model}",
  contents: ${JSON.stringify(samplePrompt)},
  config: {
    temperature: ${s.temperature},
    topP: ${s.topP},
    maxOutputTokens: ${s.maxOutputTokens},
    thinkingConfig: ${JSON.stringify(tc)},${
      session.systemInstruction
        ? `\n    systemInstruction: ${JSON.stringify(session.systemInstruction)},`
        : ""
    }
  },
});

for await (const chunk of response) {
  process.stdout.write(chunk.text);
}`;
    }

    function openCodeModal() {
      $("code-modal").hidden = false;
      $("code-modal-output").textContent = buildCodeSnippet(activeCodeTab);
    }

    /* ----------------------------------------------------------------------
       Wire Controls & Events
       ---------------------------------------------------------------------- */
    runBtn.addEventListener("click", () => runGeneration(false));

    promptInput.addEventListener("input", () => {
      promptInput.style.height = "auto";
      promptInput.style.height = Math.min(180, promptInput.scrollHeight) + "px";
      updateDraftTokens();
    });

    promptInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runGeneration(false);
      }
    });

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
        e.preventDefault();
        searchDrawer.hidden = false;
        searchInput.focus();
        searchInput.select();
      } else if (e.key === "Escape") {
        if (!searchDrawer.hidden) {
          searchDrawer.hidden = true;
          activeSearchKey = null;
          vList.render();
        }
        $("code-modal").hidden = true;
        $("drive-modal").hidden = true;
        closeEmberModal();
        closeMobileDrawers();
      }
    });

    // Responsive mobile / tablet drawer controller
    const drawerBackdrop = $("drawer-backdrop");
    const isPhone = () => window.matchMedia("(max-width: 820px)").matches;
    const isTabletOrPhone = () => window.matchMedia("(max-width: 1120px)").matches;

    function closeMobileDrawers() {
      shell.classList.remove("mobile-left-open", "mobile-right-open");
      if (drawerBackdrop) drawerBackdrop.hidden = true;
    }

    function openMobileLeft() {
      shell.classList.remove("mobile-right-open");
      shell.classList.add("mobile-left-open");
      if (drawerBackdrop) drawerBackdrop.hidden = false;
    }

    function openMobileRight() {
      shell.classList.remove("mobile-left-open");
      shell.classList.add("mobile-right-open");
      if (drawerBackdrop) drawerBackdrop.hidden = false;
    }

    // Sidebar toggles (desktop collapse vs mobile slide-over drawer)
    $("toggle-left-btn").addEventListener("click", () => {
      if (isPhone()) {
        closeMobileDrawers();
      } else {
        shell.classList.toggle("left-collapsed");
      }
    });

    $("open-left-btn").addEventListener("click", () => {
      if (isPhone()) {
        openMobileLeft();
      } else {
        shell.classList.remove("left-collapsed");
      }
    });

    $("toggle-right-btn").addEventListener("click", () => {
      if (isTabletOrPhone()) {
        if (shell.classList.contains("mobile-right-open")) {
          closeMobileDrawers();
        } else {
          openMobileRight();
        }
      } else {
        shell.classList.toggle("right-collapsed");
      }
    });

    $("close-right-btn").addEventListener("click", closeMobileDrawers);
    drawerBackdrop.addEventListener("click", closeMobileDrawers);

    // Handle phone virtual keyboard & dynamic viewport height cleanly
    function syncVisualViewport() {
      if (window.visualViewport) {
        const h = Math.round(window.visualViewport.height);
        document.documentElement.style.setProperty("--app-height", `${h}px`);
      }
      if (!isTabletOrPhone()) {
        closeMobileDrawers();
      }
      vList.render();
      if (vList.stickyBottom) {
        viewport.scrollTop = viewport.scrollHeight;
      }
    }

    if (window.visualViewport) {
      window.visualViewport.addEventListener("resize", syncVisualViewport, { passive: true });
    }
    window.addEventListener("resize", () => {
      if (!isTabletOrPhone()) closeMobileDrawers();
    }, { passive: true });
    window.addEventListener("orientationchange", () => setTimeout(syncVisualViewport, 120), {
      passive: true,
    });

    // Theme toggle
    $("theme-toggle-btn").addEventListener("click", () => {
      store.settings.theme = store.settings.theme === "dark" ? "light" : "dark";
      store.savePrefs();
      syncSettingsUI();
    });

    // New prompt & session switching
    $("new-prompt-btn").addEventListener("click", () => {
      if (isStreaming) activeAbort?.abort();
      store.createSession("Untitled prompt");
      syncWorkspace();
      updateDriveUI();
      closeMobileDrawers();
      promptInput.focus();
    });

    sessionListEl.addEventListener("click", async (e) => {
      const delBtn = e.target.closest("[data-del-session]");
      if (delBtn) {
        e.stopPropagation();
        await store.deleteSession(delBtn.dataset.delSession);
        syncWorkspace();
        updateDriveUI();
        return;
      }
      const item = e.target.closest("[data-session-id]");
      if (item) {
        if (isStreaming) activeAbort?.abort();
        store.setActiveSession(item.dataset.sessionId);
        syncWorkspace({ scrollToBottom: true });
        updateDriveUI();
        closeMobileDrawers();
      }
    });

    // Prompt title & system instructions
    titleInput.addEventListener("input", () => {
      const session = store.getActiveSession();
      session.title = titleInput.value.trim() || "Untitled prompt";
      store.scheduleSave(session);
      renderSessionList();
    });

    sysToggleBtn.addEventListener("click", () => {
      const expanded = sysToggleBtn.getAttribute("aria-expanded") === "true";
      sysToggleBtn.setAttribute("aria-expanded", String(!expanded));
      sysBody.hidden = expanded;
      if (!expanded) sysInput.focus();
    });

    sysInput.addEventListener("input", () => {
      store.setSystemInstruction(sysInput.value);
      sysPreview.textContent = sysInput.value
        ? sysInput.value.replace(/\s+/g, " ").slice(0, 90)
        : "Optional tone and style instructions for the model";
      updateTokenDisplays();
    });

    // Top bar actions
    $("clear-chat-btn").addEventListener("click", () => {
      if (isStreaming) activeAbort?.abort();
      store.clearActiveSession();
      Markdown.clearCache();
      syncWorkspace();
      showToast("Conversation cleared");
    });

    $("search-btn").addEventListener("click", () => {
      searchDrawer.hidden = !searchDrawer.hidden;
      if (!searchDrawer.hidden) {
        searchInput.focus();
        searchInput.select();
      }
    });

    $("search-close-btn").addEventListener("click", () => {
      searchDrawer.hidden = true;
      activeSearchKey = null;
      vList.render();
    });

    let searchDebounce = null;
    searchInput.addEventListener("input", () => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(() => runSearch(searchInput.value), 120);
    });
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        jumpToSearchMatch(searchCursor + (e.shiftKey ? -1 : 1));
      }
    });
    $("search-prev-btn").addEventListener("click", () => jumpToSearchMatch(searchCursor - 1));
    $("search-next-btn").addEventListener("click", () => jumpToSearchMatch(searchCursor + 1));

    // Jump buttons
    $("jump-top-btn").addEventListener("click", () => vList.scrollToTop());
    $("jump-bottom-btn").addEventListener("click", () => vList.scrollToBottom());

    // Stress Lab buttons
    document.querySelectorAll("[data-stress]").forEach((btn) => {
      btn.addEventListener("click", () => {
        closeMobileDrawers();
        runStressTest(btn.dataset.stress);
      });
    });

    // Empty-state starter cards
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        if (card.dataset.stressTrigger) {
          runStressTest(card.dataset.stressTrigger);
        } else if (card.dataset.prompt) {
          promptInput.value = card.dataset.prompt;
          runGeneration(false);
        }
      });
    });

    // Get Code modal
    $("get-code-btn").addEventListener("click", openCodeModal);
    $("close-code-modal").addEventListener("click", () => ($("code-modal").hidden = true));
    $("code-modal").addEventListener("click", (e) => {
      if (e.target === $("code-modal")) $("code-modal").hidden = true;
    });
    document.querySelectorAll("[data-code-tab]").forEach((tab) => {
      tab.addEventListener("click", () => {
        activeCodeTab = tab.dataset.codeTab;
        document.querySelectorAll("[data-code-tab]").forEach((t) => t.classList.toggle("active", t === tab));
        $("code-modal-output").textContent = buildCodeSnippet(activeCodeTab);
      });
    });
    $("copy-code-btn").addEventListener("click", () => {
      navigator.clipboard?.writeText($("code-modal-output").textContent || "");
      showToast("Code snippet copied");
    });

    // Right Run Settings bindings
    modelSelect.addEventListener("change", () => {
      const opt = modelSelect.selectedOptions[0];
      store.settings.model = modelSelect.value;
      store.settings.contextLimit = Number(opt?.dataset.limit || 1048576);
      store.savePrefs();
      syncSettingsUI();
    });

    $("sync-models-btn").addEventListener("click", async () => {
      const btn = $("sync-models-btn");
      const prev = btn.textContent;
      btn.textContent = "Syncing…";
      btn.disabled = true;
      try {
        const liveModels = await Engine.fetchAvailableModels(store.settings.apiKey);
        if (liveModels.length === 0) {
          showToast("No generateContent models returned by API");
          return;
        }
        const existingGroup = modelSelect.querySelector('optgroup[data-live-group="1"]');
        if (existingGroup) existingGroup.remove();

        const group = document.createElement("optgroup");
        group.label = `Live from API (${liveModels.length})`;
        group.dataset.liveGroup = "1";
        for (const m of liveModels) {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.dataset.limit = String(m.inputTokenLimit);
          const ctxLabel = m.inputTokenLimit >= 1_000_000
            ? `${Math.round(m.inputTokenLimit / 1_048_576)}M`
            : `${Math.round(m.inputTokenLimit / 1024)}k`;
          opt.textContent = `${m.displayName} (${ctxLabel})`;
          group.appendChild(opt);
        }
        modelSelect.prepend(group);
        modelSelect.value = store.settings.model;
        showToast(`Loaded ${liveModels.length} live models from Gemini API`);
      } catch (err) {
        showToast(err.message || "Could not sync models");
      } finally {
        btn.textContent = prev;
        btn.disabled = false;
      }
    });

    tempSlider.addEventListener("input", () => {
      store.settings.temperature = Number(tempSlider.value);
      tempVal.textContent = store.settings.temperature.toFixed(2);
      store.savePrefs();
    });

    topPSlider.addEventListener("input", () => {
      store.settings.topP = Number(topPSlider.value);
      topPVal.textContent = store.settings.topP.toFixed(2);
      store.savePrefs();
    });

    maxOutputInput.addEventListener("change", () => {
      store.settings.maxOutputTokens = Math.max(64, Number(maxOutputInput.value) || 8192);
      store.savePrefs();
    });

    thinkingLevelSelect.addEventListener("change", () => {
      store.settings.thinkingLevel = thinkingLevelSelect.value;
      store.savePrefs();
      syncSettingsUI();
    });

    thinkingBudgetToggle.addEventListener("change", () => {
      store.settings.setThinkingBudget = thinkingBudgetToggle.checked;
      thinkingBudgetSliderWrap.hidden = !store.settings.setThinkingBudget;
      thinkingDynamicHint.hidden = Boolean(store.settings.setThinkingBudget);
      store.savePrefs();
      syncSettingsUI();
    });

    thinkingBudgetSlider.addEventListener("input", () => {
      store.settings.thinkingBudget = Number(thinkingBudgetSlider.value);
      thinkingBudgetVal.textContent =
        store.settings.thinkingBudget === 0 ? "0 (Off)" : String(store.settings.thinkingBudget);
      store.savePrefs();
      syncSettingsUI();
    });

    includeThoughtsToggle.addEventListener("change", () => {
      store.settings.includeThoughts = includeThoughtsToggle.checked;
      store.savePrefs();
    });

    toolStructured.addEventListener("change", () => {
      store.settings.structuredOutput = toolStructured.checked;
      store.savePrefs();
    });

    toolCodeExec.addEventListener("change", () => {
      store.settings.codeExecution = toolCodeExec.checked;
      store.savePrefs();
    });

    toolGrounding.addEventListener("change", () => {
      store.settings.grounding = toolGrounding.checked;
      store.savePrefs();
    });

    perfHudToggle.addEventListener("change", () => {
      store.settings.showPerfHud = perfHudToggle.checked;
      perfHud.hidden = !store.settings.showPerfHud;
      store.savePrefs();
    });

    chunkSizeSelect.addEventListener("change", () => {
      store.settings.chunkSize = Number(chunkSizeSelect.value);
      store.savePrefs();
      syncWorkspace();
      showToast(`Chunk size set to ${(store.settings.chunkSize / 1000).toFixed(1)} KB`);
    });

    overscanSlider.addEventListener("input", () => {
      store.settings.overscanPx = Number(overscanSlider.value);
      overscanVal.textContent = `${store.settings.overscanPx}px`;
      vList.setOverscan(store.settings.overscanPx);
      store.savePrefs();
    });

    apiKeyInput.addEventListener("input", () => {
      store.settings.apiKey = apiKeyInput.value.trim();
      store.savePrefs();
      const hasKey = Boolean(store.settings.apiKey);
      engineModePill.textContent = hasKey ? "Live Gemini API" : "Local Simulator";
      engineModePill.classList.toggle("live", hasKey);
    });

    $("reset-settings-btn").addEventListener("click", () => {
      store.resetSettings();
      vList.setOverscan(store.settings.overscanPx);
      syncSettingsUI();
      syncWorkspace();
      showToast("Settings reset to defaults");
    });

    /* ----------------------------------------------------------------------
       Ember v5 Memory Inspector, Fact Ledger & Live Search
       ---------------------------------------------------------------------- */
    function formatCompactRatio(r) {
      if (!r || r <= 1.05) return "1.0×";
      if (r >= 100) return `${Math.round(r)}×`;
      return `${r.toFixed(1)}×`;
    }

    function getEmberBrandLabel(mode = store.settings.emberMode) {
      const m = mode || "spark-v4-webgpu";
      if (m === "spark-v4-webgpu" || m === "spark-v3-webgpu" || m === "ember-v4-webgpu") return "Ember v7 + Spark v4.1";
      if (m === "local-cuda") return "Ember Local CUDA";
      if (m === "gemini") return "Ember Gemini Dense";
      return "Ember Hybrid";
    }

    function scheduleEmberStatsRefresh() {
      if (!EmberMemory) return;
      clearTimeout(emberRefreshTimer);
      emberRefreshTimer = setTimeout(() => {
        refreshEmberSummaryUI();
        // Never auto-retrigger live search on background stats refresh (stops repeated deployment!)
        if (!emberModal.hidden && activeEmberTab !== "search") {
          renderEmberModalActiveTab();
        }
      }, 180);
    }

    function renderEmberStatsFromMeta(meta) {
      if (!meta) return;
      const enabled = Boolean(store.settings.emberEnabled);
      const ratioStr = formatCompactRatio(meta.savingsRatio);
      emberBtn.classList.toggle("active", enabled);
      emberBtn.classList.toggle("compressing", enabled && meta.compressed);
      if (!enabled) {
        emberBtnLabel.textContent = "Ember (Off)";
      } else if (meta.compressed) {
        emberBtnLabel.textContent = `Ember · ${ratioStr}`;
      } else {
        emberBtnLabel.textContent = "Ember";
      }

      const pages = meta.stats?.numPages || 0;
      const neuralPages = meta.stats?.numNeuralPages || 0;
      const facts = meta.stats?.numFacts || 0;
      const vecKb = ((meta.stats?.vectorBytes || 0) / 1024).toFixed(1);
      const neuralSuffix = pages > 0 && getActiveNeuralInfo() ? ` · ${neuralPages}/${pages} neural` : "";
      emberMiniStats.textContent = meta.compressed
        ? `${pages.toLocaleString()} pages${neuralSuffix} · ${facts} facts · ${formatCompactNumber(meta.fullTokens)} → ${formatCompactNumber(meta.sentTokens)} tok (${ratioStr})`
        : `${pages.toLocaleString()} pages${neuralSuffix} · ${facts} facts · ${vecKb} KB INT8`;
      emberLedgerTabCount.textContent = String(facts);
      updateEmberEncodingProgressUI();

      // Update Overview cards if present
      $("ember-stat-compression").textContent = ratioStr;
      $("ember-stat-compression-sub").textContent = `${formatCompactNumber(meta.fullTokens)} → ${formatCompactNumber(meta.sentTokens)} tok sent`;
      $("ember-stat-kv").textContent = `${vecKb} KB`;
      const kvRatio = Math.round(meta.stats?.kvCompressionRatio || 0);
      $("ember-stat-kv-sub").textContent =
        kvRatio > 1 ? `${kvRatio.toLocaleString()}× smaller than FP16 KV` : "INT8 concept vectors";
      const edges = meta.stats?.numGraphEdges || 0;
      $("ember-stat-pages").textContent = `${pages.toLocaleString()} pages`;
      $("ember-stat-facts").textContent = edges > 0
        ? `${facts} facts · ${edges.toLocaleString()} graph links`
        : `${facts} facts · ${meta.stats?.numProtectedEntities || 0} protected entities`;
      $("ember-stat-latency").textContent = `${Number(meta.queryMs || 0).toFixed(2)} ms`;
      $("ember-stat-backend").textContent = meta.backendUsed || "Hybrid Local INT8";

      const budget = Math.max(1500, Number(store.settings.emberBudgetTokens || 6000));
      const hotTok = meta.hotTokens || 0;
      const ledgerTok = meta.ledgerTokens || 0;
      const retTok = Math.max(0, (meta.memoryBlockTokens || 0) - ledgerTok);
      const hotPct = Math.min(100, (hotTok / budget) * 100);
      const ledgerPct = Math.min(100 - hotPct, (ledgerTok / budget) * 100);
      const retPct = Math.min(100 - hotPct - ledgerPct, (retTok / budget) * 100);

      $("ember-budget-summary").textContent = `${meta.sentTokens.toLocaleString()} / ${budget.toLocaleString()} tok`;
      $("ember-seg-hot").style.width = `${hotPct.toFixed(1)}%`;
      $("ember-seg-ledger").style.width = `${ledgerPct.toFixed(1)}%`;
      $("ember-seg-retrieved").style.width = `${retPct.toFixed(1)}%`;
      $("ember-leg-hot").textContent = formatCompactNumber(hotTok);
      $("ember-leg-ledger").textContent = formatCompactNumber(ledgerTok);
      $("ember-leg-ret").textContent = formatCompactNumber(retTok);
      $("ember-leg-saved").textContent = `Saved: ${formatCompactNumber(meta.savedTokens)} tok`;
    }

    function refreshEmberSummaryUI() {
      if (!EmberMemory) return;
      const session = store.getActiveSession();
      if (!session) return;
      const enabled = Boolean(store.settings.emberEnabled);
      const idx = EmberMemory.getIndex(session);
      const stats = idx.getStats();
      const budget = Math.max(1500, Number(store.settings.emberBudgetTokens || 6000));
      const fullTok = session.totalTokens || stats.totalTokens || 0;
      const estSent = Math.min(fullTok, budget);
      const estRatio = estSent > 0 && fullTok > estSent ? fullTok / estSent : 1.0;

      const bg = EmberMemory.getBackgroundStatus(session);
      const encPctStr = bg.running && !bg.complete && bg.total > 0 ? ` · ${bg.pct}%` : "";
      emberBtn.classList.toggle("active", enabled);
      emberBtn.classList.toggle("compressing", enabled && estRatio > 1.15);
      if (!enabled) {
        emberBtnLabel.textContent = "Ember (Off)";
      } else if (estRatio > 1.15) {
        emberBtnLabel.textContent = `Ember · ${formatCompactRatio(estRatio)}${encPctStr}`;
      } else {
        emberBtnLabel.textContent = encPctStr ? `Ember${encPctStr}` : "Ember";
      }

      const vecKb = (stats.vectorBytes / 1024).toFixed(1);
      const neuralSuffix = stats.numPages > 0 && getActiveNeuralInfo() ? ` · ${stats.numNeuralPages}/${stats.numPages} neural` : "";
      emberMiniStats.textContent =
        estRatio > 1.15
          ? `${stats.numPages.toLocaleString()} pages${neuralSuffix} · ${stats.numFacts} facts · ~${formatCompactRatio(estRatio)} savings (${vecKb} KB INT8)`
          : `${stats.numPages.toLocaleString()} pages${neuralSuffix} · ${stats.numFacts} facts · ${vecKb} KB INT8`;
      emberLedgerTabCount.textContent = String(stats.numFacts);
      updateEmberEncodingProgressUI();
    }

    function updateEmberEncodingProgressUI() {
      if (!EmberMemory) return;
      const session = store.getActiveSession();
      const info = getActiveNeuralInfo();
      const neural = info?.runtime;
      const idx = session ? EmberMemory.getIndex(session) : null;
      const totalPages = idx ? idx.pages.length : 0;
      const donePages = idx ? (idx.neuralEncodedCount || 0) : 0;
      const totalKws = idx ? idx.kwList.length : 0;
      const doneKws = idx ? (idx.kwNeuralEncodedCount || 0) : 0;
      const total = totalPages + totalKws;
      const done = donePages + doneKws;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      const remaining = Math.max(0, total - done);
      const bg = EmberMemory.getBackgroundStatus(session);
      const manualActive = Boolean(emberManualIndexAbort);
      const isIndexing = manualActive || bg.running;

      // 1) Update modal Neural Page + KW Encoding strip
      const cardEl = $("ember-encode-card");
      const summaryEl = $("ember-encode-summary");
      const stateEl = $("ember-encode-state");
      const fillEl = $("ember-encode-fill");
      const btnEl = $("ember-index-now-btn");
      if (cardEl) {
        cardEl.hidden = !info;
      }
      if (info && summaryEl && stateEl && fillEl && btnEl) {
        summaryEl.textContent = `${donePages.toLocaleString()}/${totalPages.toLocaleString()} pages · ${doneKws.toLocaleString()}/${totalKws.toLocaleString()} KWs (${pct}%)`;
        fillEl.style.width = `${pct}%`;
        if (totalPages === 0) {
          stateEl.textContent = "Empty";
          stateEl.classList.remove("active");
          btnEl.textContent = "Index all";
          btnEl.disabled = true;
        } else if (manualActive) {
          stateEl.textContent = "Encoding…";
          stateEl.classList.add("active");
          btnEl.textContent = "Stop";
          btnEl.disabled = false;
        } else if (done >= total) {
          stateEl.textContent = "100% Indexed ✓";
          stateEl.classList.add("active");
          btnEl.textContent = "Indexed ✓";
          btnEl.disabled = true;
        } else if (!neural?.loaded) {
          stateEl.textContent = neural?.loadingPromise ? "Loading model…" : "Model not loaded";
          stateEl.classList.remove("active");
          btnEl.textContent = `Load & index (${remaining})`;
          btnEl.disabled = Boolean(neural?.loadingPromise);
        } else if (bg.running) {
          stateEl.textContent = "Indexing in background…";
          stateEl.classList.add("active");
          btnEl.textContent = `Index now (${remaining})`;
          btnEl.disabled = false;
        } else {
          stateEl.textContent = !emberModal.hidden ? "Paused while inspecting" : "Pending";
          stateEl.classList.remove("active");
          btnEl.textContent = `Index remaining (${remaining})`;
          btnEl.disabled = false;
        }
      }

      // 2) Update sidebar neural status bar & top toolbar badge when model is loaded (not downloading)
      if (info && neural && neural.loaded && !neural.loadingPromise && emberNeuralStatus) {
        const st = neural.getStatus();
        const devTag = st.gpuReady
          ? `WebGPU (${st.adapterName || "GPU"})`
          : (st.error ? `CPU (${st.error})` : "CPU");
        if (total > 0 && done < total) {
          const phase = donePages < totalPages
            ? `pages ${donePages}/${totalPages}`
            : `KW cache ${doneKws}/${totalKws}`;
          emberNeuralStatus.textContent = isIndexing
            ? `Encoding ${phase} (${pct}%) · ${devTag}`
            : `Encoded ${phase} (${pct}%) · ${devTag}`;
          if (emberNeuralTrack && emberNeuralFill) {
            emberNeuralTrack.hidden = false;
            emberNeuralFill.style.width = `${pct}%`;
          }
          if (emberLoadNeuralBtn) {
            emberLoadNeuralBtn.textContent = isIndexing ? `${pct}%` : "Index";
            emberLoadNeuralBtn.disabled = isIndexing;
          }
        } else {
          emberNeuralStatus.textContent = totalPages > 0
            ? `${info.shortName} · ${totalPages} pages + ${totalKws} KWs · ${devTag}`
            : `${info.shortName} Ready · ${devTag}`;
          if (emberNeuralTrack) emberNeuralTrack.hidden = true;
          if (emberLoadNeuralBtn) {
            emberLoadNeuralBtn.textContent = "Ready ✓";
            emberLoadNeuralBtn.disabled = true;
          }
        }
      }

      // 3) Reflect live % on top-bar Ember pill while encoding
      if (store.settings.emberEnabled && total > 0 && isIndexing && done < total) {
        const curText = emberBtnLabel.textContent || "Ember";
        const base = curText.replace(/\s·\s\d+%$/, "");
        emberBtnLabel.textContent = `${base} · ${pct}%`;
      } else if (store.settings.emberEnabled && emberBtnLabel.textContent.includes("%")) {
        emberBtnLabel.textContent = emberBtnLabel.textContent.replace(/\s·\s\d+%$/, "");
      }
    }

    async function runManualIndexAllPages() {
      if (!EmberMemory) return;
      if (emberManualIndexAbort) {
        emberManualIndexAbort.abort();
        emberManualIndexAbort = null;
        updateEmberEncodingProgressUI();
        return;
      }
      const session = store.getActiveSession();
      const info = getActiveNeuralInfo();
      if (!session || !info || !info.runtime) return;
      const neural = info.runtime;
      if (!neural.loaded) {
        const ok = await loadEmberNeuralEncoder(true);
        if (!ok) return;
      }
      const idx = EmberMemory.getIndex(session);
      idx._ensureNeuralDenseSpace(neural);
      const missingIds = [];
      for (let i = 0; i < idx.pages.length; i++) {
        if (!idx.pages[i].denseQ) missingIds.push(i);
      }
      if (missingIds.length === 0 && idx.kwNeuralEncodedCount >= idx.kwList.length) {
        updateEmberEncodingProgressUI();
        return;
      }

      const controller = new AbortController();
      emberManualIndexAbort = controller;
      updateEmberEncodingProgressUI();
      try {
        const useGpu = store.settings.emberWebGPU !== false;
        if (missingIds.length > 0) {
          await idx.encodeNeuralPages(
            missingIds,
            useGpu,
            controller.signal,
            () => updateEmberEncodingProgressUI(),
            null,
            neural
          );
        }
        if (!controller.signal.aborted && idx.kwNeuralEncodedCount < idx.kwList.length) {
          await idx.encodeNeuralKeywords(
            0,
            useGpu,
            controller.signal,
            () => updateEmberEncodingProgressUI(),
            null,
            neural
          );
        }
      } finally {
        if (emberManualIndexAbort === controller) {
          emberManualIndexAbort = null;
        }
        updateEmberEncodingProgressUI();
        refreshEmberSummaryUI();
      }
    }

    async function refreshEmberOverviewPreview() {
      if (!EmberMemory) return;
      const previewSeq = ++emberPreviewSeq;
      const session = store.getActiveSession();
      const previewEl = $("ember-payload-preview");
      const brandLabel = getEmberBrandLabel(store.settings.emberMode);
      if (!session || session.turns.length === 0) {
        refreshEmberSummaryUI();
        $("ember-stat-compression").textContent = "1.0×";
        $("ember-stat-compression-sub").textContent = "0 → 0 tok sent";
        $("ember-stat-kv").textContent = "0.0 KB";
        $("ember-stat-kv-sub").textContent = "INT8 concept vectors";
        $("ember-stat-pages").textContent = "0 pages";
        $("ember-stat-facts").textContent = "0 facts · 0 protected entities";
        $("ember-stat-latency").textContent = "0.00 ms";
        $("ember-budget-summary").textContent = `0 / ${Number(store.settings.emberBudgetTokens || 6000).toLocaleString()} tok`;
        $("ember-seg-hot").style.width = "0%";
        $("ember-seg-ledger").style.width = "0%";
        $("ember-seg-retrieved").style.width = "0%";
        previewEl.textContent =
          `Add turns to this session or run a Stress Lab test (+1M Tokens) to preview ${brandLabel}'s compressed context payload.`;
        return;
      }

      // Instant <1ms local preview without spending Gemini API quota or blocking WebGPU
      const pack = await EmberMemory.buildCompressedContext({
        session,
        settings: store.settings,
        previewOnly: true,
      });
      if (previewSeq !== emberPreviewSeq) return;
      renderEmberStatsFromMeta(pack.meta);

      const sysPreviewStr = pack.systemInstruction
        ? pack.systemInstruction.slice(0, 2600) +
          (pack.systemInstruction.length > 2600 ? `\n... [${pack.systemInstruction.length - 2600} more chars]` : "")
        : "(empty)";
      const turnsPreview = pack.contents
        .map((c, i) => {
          const txt = c.parts?.[0]?.text || "";
          const clip = txt.slice(0, 260) + (txt.length > 260 ? "…" : "");
          return `  ${i + 1}. [${c.role}] ${clip.replace(/\n/g, " ")}`;
        })
        .join("\n");

      const isToolMode = pack.meta.deliveryMode === "tool";
      const toolsSection = isToolMode
        ? `\n\n--- tools (On-Demand Ember Function Declarations: ${(pack.tools || []).length}) ---\n` +
          ((pack.tools || []).length > 0
            ? (pack.tools || []).map((t) => `  • ${t.name}(${Object.keys(t.parameters?.properties || {}).join(", ")})`).join("\n")
            : "  (No archived turns yet — tools auto-attach once history exceeds hot window)")
        : "";
      const sysHeader = isToolMode
        ? "--- systemInstruction (On-Demand Ember Tool Manifest — zero passive dump!) ---"
        : "--- systemInstruction (Canonical Ledger + Origin Anchors + Top-K Retrieved Scenes) ---";

      previewEl.textContent =
        `=== ${brandLabel.toUpperCase()} PAYLOAD [${isToolMode ? "ON-DEMAND TOOL" : "NATIVE FEED"}] (${pack.meta.fullTokens.toLocaleString()} -> ${pack.meta.sentTokens.toLocaleString()} tok | ${formatCompactRatio(pack.meta.savingsRatio)}) ===\n\n` +
        `${sysHeader}\n` +
        `${sysPreviewStr}${toolsSection}\n\n` +
        `--- contents (Tier-1 Hot Sliding Window: ${pack.contents.length} turns, ${pack.meta.hotTokens.toLocaleString()} tok) ---\n` +
        `${turnsPreview}`;
    }

    function renderEmberLedgerTab() {
      if (!EmberMemory) return;
      const session = store.getActiveSession();
      const listEl = $("ember-ledger-list");
      const filterQ = ($("ember-ledger-filter").value || "").trim().toLowerCase();
      const idx = EmberMemory.getIndex(session);
      const allFacts = idx?.facts || [];
      emberLedgerTabCount.textContent = String(allFacts.length);

      const filtered = allFacts.filter((f) => {
        if (activeFactCat === "PINNED" && !(f.pinned || f.manual)) return false;
        if (activeFactCat !== "ALL" && activeFactCat !== "PINNED" && f.category !== activeFactCat) return false;
        if (filterQ && !`${f.key} ${f.value} ${f.category}`.toLowerCase().includes(filterQ)) return false;
        return true;
      });

      if (filtered.length === 0) {
        listEl.innerHTML =
          '<div class="drive-empty-msg">No matching facts in the ledger. Exact codes, named entities, and [STATE:] updates are extracted automatically, or pin one above.</div>';
        return;
      }

      const ordered = filtered.slice().reverse();
      const LEDGER_DOM_CAP = 120;
      const visible = emberLedgerShowAll ? ordered : ordered.slice(0, LEDGER_DOM_CAP);
      const hiddenCount = ordered.length - visible.length;

      listEl.innerHTML =
        visible
          .map((f) => {
            const isPinned = Boolean(f.pinned || f.manual);
            const catClass = `cat-${String(f.category || "ENTITY").toLowerCase()}`;
            return `
              <div class="ember-fact-row ${isPinned ? "pinned" : ""}" data-fact-id="${Markdown.escapeHtml(f.id)}">
                <div class="ember-fact-main">
                  <div class="ember-fact-head">
                    <span class="ember-cat-badge ${catClass}">${Markdown.escapeHtml(f.category)}</span>
                    ${isPinned ? '<span class="ember-cat-badge cat-pinned">PINNED</span>' : ""}
                    <strong class="ember-fact-key">${Markdown.escapeHtml(f.key)}</strong>
                    <span class="ember-fact-turn">Turn ${f.sourceTurn + 1}</span>
                  </div>
                  <div class="ember-fact-val">${Markdown.escapeHtml(f.value)}</div>
                </div>
                <div class="ember-fact-actions">
                  <button type="button" class="turn-action-btn" data-fact-pin="${Markdown.escapeHtml(f.id)}">${isPinned ? "Unpin" : "Pin"}</button>
                  <button type="button" class="turn-action-btn danger" data-fact-del="${Markdown.escapeHtml(f.id)}">Delete</button>
                </div>
              </div>
            `;
          })
          .join("") +
        (hiddenCount > 0
          ? `<button type="button" class="toolbar-btn ember-show-all-btn" data-ledger-show-all="1">Show remaining ${hiddenCount.toLocaleString()} facts (${ordered.length.toLocaleString()} total)</button>`
          : "");
    }

    function renderEmberSearchHits(hits, resultsEl) {
      if (!hits || hits.length === 0) {
        resultsEl.innerHTML = '<div class="drive-empty-msg">No indexed pages yet. Add turns or run Stress Lab first.</div>';
        return;
      }
      resultsEl.innerHTML = hits
        .map((h, i) => {
          const snippet = Markdown.escapeHtml(String(h.text || "").slice(0, 520));
          const hopBadge = h.hop === 2 && h.viaTurn >= 0
            ? `<span class="ember-hop-pill">${h.linkKind === "EntityHyperlink" ? "2-hop Entity" : "2-hop Concept"} via T${h.viaTurn + 1}</span>`
            : "";
          const kwBadge = h.matchedKw
            ? `<span class="ember-kw-pill">KW: ${Markdown.escapeHtml(h.matchedKw)}</span>`
            : "";
          return `
            <article class="ember-hit-card">
              <div class="ember-hit-head">
                <div class="ember-hit-title">
                  <strong>#${i + 1} · Turn ${h.turnIndex + 1} (${Markdown.escapeHtml(h.role)})</strong>
                  <span class="ember-score-pill">score ${Number(h.score || 0).toFixed(2)}</span>
                  ${kwBadge}${hopBadge}
                  <span class="ember-score-sub">sem ${Number(h.semCos || 0).toFixed(2)} · lex ${Number(h.lexNorm || 0).toFixed(2)} · dens ${Number(h.density || 0).toFixed(2)}</span>
                </div>
                <button type="button" class="turn-action-btn" data-jump-turn="${h.turnIndex}">Jump to turn</button>
              </div>
              <pre class="ember-hit-snippet">${snippet}${h.text.length > 520 ? "…" : ""}</pre>
            </article>
          `;
        })
        .join("");
    }

    function cancelEmberLiveSearch() {
      if (emberSearchAbort) {
        emberSearchAbort.abort();
        emberSearchAbort = null;
      }
    }

    async function runEmberLiveSearch(queryText) {
      if (!EmberMemory) return;
      cancelEmberLiveSearch();
      const seq = ++emberSearchSeq;
      const controller = new AbortController();
      emberSearchAbort = controller;
      const { signal } = controller;

      const session = store.getActiveSession();
      const metaEl = $("ember-search-meta");
      const resultsEl = $("ember-search-results");
      const q = (queryText || "").trim();
      if (!q) {
        emberLastSearchKey = "";
        metaEl.textContent = `Enter a query to run ${getEmberBrandLabel()} hybrid INT8 semantic + BM25 retrieval across all turns.`;
        resultsEl.innerHTML = "";
        return;
      }

      const idx = EmberMemory.getIndex(session);
      const useGpu = store.settings.emberWebGPU !== false;
      const topK = Math.max(5, Number(store.settings.emberTopK || 4));
      const expandNeighbors = Number(store.settings.emberExpandNeighbors ?? 2);
      emberLastSearchKey = `${session?.id || ""}:${idx.pages.length}:${store.settings.emberMode}:${q}`;

      // Stage 1: Instant <1ms Hybrid Local INT8 + BM25 search across ALL pages (zero wait, zero freeze!)
      const fastRes = await idx.queryAsync(q, {
        topK,
        expandNeighbors,
        useWebGPU: useGpu,
      });
      if (signal.aborted || seq !== emberSearchSeq) return;
      updateEmberWebGPUChip();
      renderEmberSearchHits(fastRes.hits, resultsEl);
      metaEl.textContent = `Found ${fastRes.hits.length} scene windows across ${idx.pages.length.toLocaleString()} INT8 pages in ${fastRes.queryMs.toFixed(2)} ms (${fastRes.computeDevice}).`;

      // Stage 2: Optional Targeted Neural Rerank (Ember v6.2 + Spark v3.1 OR Ember v5; loads ONCE, cached!)
      const searchNeural = getActiveNeuralInfo(store.settings.emberMode);
      if (searchNeural && searchNeural.runtime && idx.pages.length > 0) {
        const neural = searchNeural.runtime;
        if (!neural.loaded) {
          if (emberNeuralLoadFailed) {
            metaEl.textContent += " · Neural model offline (click Retry in Settings to load).";
            return;
          }
          metaEl.textContent = `Showing instant results (${fastRes.queryMs.toFixed(1)} ms) · Loading ${searchNeural.shortName} once…`;
          const ok = await loadEmberNeuralEncoder(false);
          if (signal.aborted || seq !== emberSearchSeq || !ok) return;
        }

        const tNeural0 = performance.now();
        idx._ensureNeuralDenseSpace(neural);
        // Encode all pages for sessions <= 48 pages (zero lexical gate!), or top candidates + unencoded tail on huge sessions
        const candLimit = idx.pages.length <= 48 ? idx.pages.length : Math.max(24, topK * 4);
        const candIds = idx.getTopCandidatePageIds(q, candLimit);
        const uncachedCount = candIds.reduce((n, pid) => n + (idx.pages[pid]?.denseQ ? 0 : 1), 0);

        if (uncachedCount > 0) {
          await idx.encodeNeuralPages(candIds, useGpu, signal, ({ done, total }) => {
            if (!signal.aborted && seq === emberSearchSeq) {
              metaEl.textContent = `Encoding with ${searchNeural.shortName} (${done}/${total} pages)…`;
              updateEmberEncodingProgressUI();
            }
          }, null, neural);
          if (signal.aborted || seq !== emberSearchSeq) return;
          updateEmberEncodingProgressUI();
        }

        const denseQueryVec = await idx.encodeNeuralQuery(q, useGpu, neural);
        if (signal.aborted || seq !== emberSearchSeq || !denseQueryVec) return;

        const neuralRes = await idx.queryAsync(q, {
          topK,
          expandNeighbors,
          useWebGPU: useGpu,
          denseQueryVec,
        });
        if (signal.aborted || seq !== emberSearchSeq) return;
        const totalNeuralMs = performance.now() - tNeural0;
        const nst = neural.getStatus();
        const label = nst.gpuReady && useGpu
          ? `${searchNeural.shortName} · WebGPU (${nst.adapterName || "GPU"})`
          : `${searchNeural.shortName} · CPU`;
        const coverageNote = idx.neuralEncodedCount < idx.pages.length
          ? ` — click "Index remaining" in Overview for 100% semantic coverage`
          : "";
        metaEl.textContent = `Found ${neuralRes.hits.length} scene windows across ${idx.pages.length.toLocaleString()} pages (${idx.neuralEncodedCount}/${idx.pages.length} neural-encoded) in ${totalNeuralMs.toFixed(1)} ms (${label})${coverageNote}.`;
        renderEmberSearchHits(neuralRes.hits, resultsEl);
      }
    }

    function renderEmberModalActiveTab() {
      document.querySelectorAll("[data-ember-tab]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.emberTab === activeEmberTab);
      });
      $("ember-pane-overview").hidden = activeEmberTab !== "overview";
      $("ember-pane-ledger").hidden = activeEmberTab !== "ledger";
      $("ember-pane-search").hidden = activeEmberTab !== "search";

      if (activeEmberTab === "overview") {
        refreshEmberOverviewPreview();
      } else if (activeEmberTab === "ledger") {
        renderEmberLedgerTab();
      } else if (activeEmberTab === "search") {
        const q = $("ember-search-input").value.trim();
        const session = store.getActiveSession();
        const idx = session ? EmberMemory.getIndex(session) : null;
        const key = `${session?.id || ""}:${idx?.pages.length || 0}:${store.settings.emberMode}:${q}`;
        if (q && key !== emberLastSearchKey) runEmberLiveSearch(q);
      }
    }

    function closeEmberModal() {
      cancelEmberLiveSearch();
      if (emberManualIndexAbort) {
        emberManualIndexAbort.abort();
        emberManualIndexAbort = null;
      }
      emberModal.hidden = true;
      if (EmberMemory && typeof EmberMemory.setUiBusy === "function") {
        EmberMemory.setUiBusy(false);
        if (store.settings.emberEnabled && !isStreaming) {
          EmberMemory.scheduleBackgroundNeuralIndex(store.getActiveSession(), store.settings);
        }
      }
      updateEmberEncodingProgressUI();
    }

    function openEmberModal(tab = "overview") {
      activeEmberTab = tab;
      emberLedgerShowAll = false;
      if (EmberMemory && typeof EmberMemory.setUiBusy === "function") {
        EmberMemory.setUiBusy(true);
      }
      if (emberModalTitle) {
        emberModalTitle.textContent = `${getEmberBrandLabel()} Memory`;
      }
      emberModal.hidden = false;
      renderEmberModalActiveTab();
      updateEmberEncodingProgressUI();
      EmberMemory?.hydrateSessionFromCache?.(store.getActiveSession()).then(() => {
        if (!emberModal.hidden) updateEmberEncodingProgressUI();
      });
      if (tab === "search") $("ember-search-input").focus();
    }

    // Live background encoding progress updates (sidebar bar, top Ember pill, modal progress strip)
    if (EmberMemory && typeof EmberMemory.setBackgroundProgressListener === "function") {
      EmberMemory.setBackgroundProgressListener(() => {
        updateEmberEncodingProgressUI();
      });
    }
    $("ember-index-now-btn")?.addEventListener("click", runManualIndexAllPages);

    // Pause background neural GPU/CPU slices while user is actively scrolling, typing, or tapping
    if (EmberMemory && typeof EmberMemory.noteUserActivity === "function") {
      const markActive = () => EmberMemory.noteUserActivity(1400);
      window.addEventListener("wheel", markActive, { passive: true });
      window.addEventListener("pointerdown", markActive, { passive: true });
      window.addEventListener("keydown", markActive, { passive: true });
      window.addEventListener("touchstart", markActive, { passive: true });
    }

    emberBtn.addEventListener("click", () => openEmberModal("overview"));
    $("open-ember-modal-btn").addEventListener("click", () => {
      closeMobileDrawers();
      openEmberModal("overview");
    });
    $("close-ember-modal").addEventListener("click", closeEmberModal);
    emberModal.addEventListener("click", (e) => {
      if (e.target === emberModal) closeEmberModal();
    });

    document.querySelectorAll("[data-ember-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeEmberTab = btn.dataset.emberTab;
        renderEmberModalActiveTab();
      });
    });

    // Ember Run Settings listeners
    emberEnabledToggle.addEventListener("change", () => {
      store.settings.emberEnabled = emberEnabledToggle.checked;
      store.savePrefs();
      syncSettingsUI();
      const brand = getEmberBrandLabel();
      showToast(store.settings.emberEnabled ? `${brand} Memory enabled` : `${brand} Memory disabled (sending full context)`);
    });

    emberBudgetSlider.addEventListener("input", () => {
      store.settings.emberBudgetTokens = Number(emberBudgetSlider.value);
      emberBudgetVal.textContent = `${store.settings.emberBudgetTokens.toLocaleString()} tok`;
      store.savePrefs();
      scheduleEmberStatsRefresh();
    });

    emberHotSlider.addEventListener("input", () => {
      store.settings.emberHotTurns = Number(emberHotSlider.value);
      emberHotVal.textContent = String(store.settings.emberHotTurns);
      store.savePrefs();
      scheduleEmberStatsRefresh();
    });

    emberTopkSlider.addEventListener("input", () => {
      store.settings.emberTopK = Number(emberTopkSlider.value);
      emberTopkVal.textContent = String(store.settings.emberTopK);
      store.savePrefs();
    });

    emberExpandSelect.addEventListener("change", () => {
      store.settings.emberExpandNeighbors = Number(emberExpandSelect.value);
      store.savePrefs();
    });

    function updateEmberWebGPUChip() {
      if (!EmberMemory || !emberWebgpuChip) return;
      const st = EmberMemory.getWebGPUStatus();
      const enabled = store.settings.emberWebGPU !== false;
      if (!st.supported) {
        emberWebgpuChip.textContent = "CPU only";
        emberWebgpuChip.classList.remove("active");
        emberWebgpuToggle.disabled = true;
      } else if (!enabled) {
        emberWebgpuChip.textContent = "CPU";
        emberWebgpuChip.classList.remove("active");
        emberWebgpuToggle.disabled = false;
      } else if (st.ready) {
        emberWebgpuChip.textContent = "WebGPU";
        emberWebgpuChip.title = st.adapterName || "WebGPU Compute Ready";
        emberWebgpuChip.classList.add("active");
        emberWebgpuToggle.disabled = false;
      } else {
        emberWebgpuChip.textContent = "Ready";
        emberWebgpuChip.classList.add("active");
        emberWebgpuToggle.disabled = false;
      }
    }

    function getActiveNeuralInfo(mode = store.settings.emberMode) {
      const m = mode || "spark-v4-webgpu";
      if (m === "spark-v4-webgpu" || m === "spark-v3-webgpu" || m === "ember-v4-webgpu") {
        return {
          mode: "spark-v4-webgpu",
          runtime: AIStudio.SparkNeural || null,
          shortName: "Ember v7 + Spark v4.1 INT8",
          idleText: "Ember v7 + Spark v4.1 INT8 (131.8 MiB · cached once)",
          loadArgs: ["models/ember_v7_enc_int8.bin", "models/spark_v4_int8.bin"],
        };
      }
      return null;
    }

    function updateEmberNeuralUI(progress = null) {
      if (!emberNeuralStatus || !emberLoadNeuralBtn) return;
      const info = getActiveNeuralInfo();
      const neural = info?.runtime;
      if (!info || !neural) {
        emberNeuralStatus.textContent = "Neural runtime unavailable";
        emberLoadNeuralBtn.disabled = true;
        return;
      }
      if (progress) {
        emberNeuralStatus.textContent = progress.stage;
        if (emberNeuralTrack && emberNeuralFill) {
          emberNeuralTrack.hidden = false;
          emberNeuralFill.style.width = `${Math.max(0, Math.min(100, progress.pct || 0))}%`;
        }
        emberLoadNeuralBtn.disabled = true;
        emberLoadNeuralBtn.textContent = `${progress.pct || 0}%`;
        return;
      }
      const st = neural.getStatus();
      if (st.loaded) {
        emberNeuralStatus.textContent = st.gpuReady
          ? `${info.shortName} Ready · WebGPU (${st.adapterName || "GPU"})`
          : `${info.shortName} Ready · CPU`;
        emberLoadNeuralBtn.textContent = "Ready ✓";
        emberLoadNeuralBtn.disabled = true;
        if (emberNeuralTrack) emberNeuralTrack.hidden = true;
      } else if (st.error) {
        emberNeuralStatus.textContent = `Not loaded (${st.error})`;
        emberLoadNeuralBtn.textContent = "Retry";
        emberLoadNeuralBtn.disabled = false;
        if (emberNeuralTrack) emberNeuralTrack.hidden = true;
      } else {
        emberNeuralStatus.textContent = info.idleText;
        emberLoadNeuralBtn.textContent = "Load";
        emberLoadNeuralBtn.disabled = false;
        if (emberNeuralTrack) emberNeuralTrack.hidden = true;
      }
    }

    async function loadEmberNeuralEncoder(isManualRetry = false) {
      const info = getActiveNeuralInfo();
      const neural = info?.runtime;
      if (!info || !neural || neural.loaded) {
        updateEmberNeuralUI();
        return Boolean(neural?.loaded);
      }
      if (isManualRetry) emberNeuralLoadFailed = false;
      // Coalesce concurrent calls without triggering duplicate downloads or toast spam!
      const alreadyInFlight = Boolean(neural.loadingPromise);
      const onProg = alreadyInFlight ? null : (p) => updateEmberNeuralUI(p);
      try {
        await neural.load(info.loadArgs[0], onProg, info.loadArgs[1]);
        emberNeuralLoadFailed = false;
        updateEmberNeuralUI();
        if (EmberMemory && store.settings.emberEnabled) {
          EmberMemory.scheduleBackgroundNeuralIndex(store.getActiveSession(), store.settings);
        }
        if (!alreadyInFlight) {
          const st = neural.getStatus();
          showToast(
            st.gpuReady
              ? `${info.shortName} loaded on WebGPU (${st.adapterName || "GPU"})`
              : `${info.shortName} loaded (CPU INT8)`
          );
        }
        return true;
      } catch (err) {
        emberNeuralLoadFailed = true;
        updateEmberNeuralUI();
        if (EmberMemory && store.settings.emberEnabled) {
          EmberMemory.scheduleBackgroundNeuralIndex(store.getActiveSession(), store.settings);
        }
        if (!alreadyInFlight) {
          showToast(err?.message || `Could not load ${info.shortName}`);
        }
        return false;
      }
    }

    if (emberDeliverySelect) {
      emberDeliverySelect.addEventListener("change", () => {
        store.settings.emberDelivery = emberDeliverySelect.value;
        store.savePrefs();
        syncSettingsUI();
        const eff = EmberMemory ? EmberMemory.resolveDeliveryMode(store.settings) : "native";
        showToast(
          eff === "tool"
            ? "Ember delivery: On-Demand Tool (model calls Ember when needed)"
            : "Ember delivery: Native Feed (auto-injects compressed memory)"
        );
      });
    }

    emberModeSelect.addEventListener("change", () => {
      store.settings.emberMode = emberModeSelect.value;
      emberCudaUrlWrap.hidden = emberModeSelect.value !== "local-cuda";
      const isNeural = emberModeSelect.value === "spark-v4-webgpu";
      if (emberNeuralBox) emberNeuralBox.hidden = !isNeural;
      const brand = getEmberBrandLabel(emberModeSelect.value);
      if (emberCardTitle) emberCardTitle.textContent = brand;
      if (emberModalTitle) emberModalTitle.textContent = `${brand} Memory`;
      emberBtn.title = `${brand} Memory Inspector — Concept Pages, Fact Ledger & Live Search`;
      store.savePrefs();
      updateEmberNeuralUI();
      if (isNeural) {
        loadEmberNeuralEncoder(false);
      }
    });

    if (emberLoadNeuralBtn) {
      emberLoadNeuralBtn.addEventListener("click", () => {
        const info = getActiveNeuralInfo();
        if (info?.runtime?.loaded) {
          runManualIndexAllPages();
        } else {
          loadEmberNeuralEncoder(true);
        }
      });
    }

    emberWebgpuToggle.addEventListener("change", async () => {
      store.settings.emberWebGPU = emberWebgpuToggle.checked;
      store.savePrefs();
      if (store.settings.emberWebGPU && EmberMemory) {
        await EmberMemory.initWebGPU();
      }
      updateEmberWebGPUChip();
      const st = EmberMemory?.getWebGPUStatus();
      showToast(
        store.settings.emberWebGPU && st?.ready
          ? `Ember WebGPU active (${st.adapterName || "GPU"})`
          : "Ember switched to CPU INT8 scoring"
      );
    });

    // Warm-initialize WebGPU adapter in the background without blocking first paint
    // (Keep Ember v5 53.6 MiB download strictly lazy: triggers when user selects Neural mode, clicks Load, or overflows a long chat)
    if (EmberMemory && store.settings.emberWebGPU !== false) {
      EmberMemory.initWebGPU().then(updateEmberWebGPUChip);
    }

    emberCudaUrlInput.addEventListener("input", () => {
      store.settings.emberCudaUrl = emberCudaUrlInput.value.trim() || "http://127.0.0.1:8787";
      store.savePrefs();
    });

    $("ember-refresh-preview-btn").addEventListener("click", refreshEmberOverviewPreview);
    $("ember-copy-payload-btn").addEventListener("click", () => {
      navigator.clipboard?.writeText($("ember-payload-preview").textContent || "");
      showToast("Compressed payload preview copied");
    });

    // Ledger tab controls
    $("ember-ledger-cat-pills").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-fact-cat]");
      if (!btn) return;
      activeFactCat = btn.dataset.factCat;
      emberLedgerShowAll = false;
      $("ember-ledger-cat-pills")
        .querySelectorAll("[data-fact-cat]")
        .forEach((b) => b.classList.toggle("active", b === btn));
      renderEmberLedgerTab();
    });

    $("ember-ledger-filter").addEventListener("input", () => {
      clearTimeout(emberLedgerFilterTimer);
      emberLedgerShowAll = false;
      emberLedgerFilterTimer = setTimeout(renderEmberLedgerTab, 120);
    });

    $("ember-add-fact-form").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!EmberMemory) return;
      const cat = $("ember-new-fact-cat").value;
      const key = $("ember-new-fact-key").value.trim();
      const val = $("ember-new-fact-val").value.trim();
      if (!key || !val) return;
      const session = store.getActiveSession();
      EmberMemory.addManualFact(session, cat, key, val);
      store.scheduleSave(session);
      $("ember-new-fact-key").value = "";
      $("ember-new-fact-val").value = "";
      renderEmberLedgerTab();
      refreshEmberSummaryUI();
      showToast(`Pinned [${cat}] ${key} to Ember Fact Ledger`);
    });

    $("ember-ledger-list").addEventListener("click", (e) => {
      if (e.target.closest("[data-ledger-show-all]")) {
        emberLedgerShowAll = true;
        renderEmberLedgerTab();
        return;
      }
      const pinBtn = e.target.closest("[data-fact-pin]");
      const delBtn = e.target.closest("[data-fact-del]");
      const session = store.getActiveSession();
      if (!session || !EmberMemory) return;
      if (pinBtn) {
        EmberMemory.togglePinFact(session, pinBtn.dataset.factPin);
        store.scheduleSave(session);
        renderEmberLedgerTab();
        refreshEmberSummaryUI();
      } else if (delBtn) {
        EmberMemory.removeFact(session, delBtn.dataset.factDel);
        store.scheduleSave(session);
        renderEmberLedgerTab();
        refreshEmberSummaryUI();
        showToast("Removed fact from ledger");
      }
    });

    // Live Search tab controls
    $("ember-search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runEmberLiveSearch($("ember-search-input").value);
    });

    $("ember-search-results").addEventListener("click", (e) => {
      const jumpBtn = e.target.closest("[data-jump-turn]");
      if (!jumpBtn) return;
      const targetTurn = Number(jumpBtn.dataset.jumpTurn);
      const blockIdx = virtualBlocks.findIndex((b) => b.turnIndex === targetTurn);
      closeEmberModal();
      if (blockIdx >= 0) {
        activeSearchKey = virtualBlocks[blockIdx].key;
        vList.scrollToIndex(blockIdx, "center");
        showToast(`Jumped to Turn ${targetTurn + 1}`);
      }
    });

    /* ----------------------------------------------------------------------
       Google Drive Integration & JSON Export/Import
       ---------------------------------------------------------------------- */
    const drive = new GoogleDriveClient();
    const driveModal = $("drive-modal");
    const driveBtn = $("drive-btn");
    const driveBtnLabel = $("drive-btn-label");
    const driveStatusBadge = $("drive-status-badge");
    const driveAccountName = $("drive-account-name");
    const driveAccountSub = $("drive-account-sub");
    const driveConnectBtn = $("drive-connect-btn");
    const driveDisconnectBtn = $("drive-disconnect-btn");
    const driveClientIdInput = $("drive-client-id-input");
    const driveAutoSyncToggle = $("drive-autosync-toggle");
    const driveReadonlyToggle = $("drive-readonly-toggle");
    const driveSaveNowBtn = $("drive-save-now-btn");
    const driveRefreshBtn = $("drive-refresh-btn");
    const driveFilterInput = $("drive-filter-input");
    const driveFilesList = $("drive-files-list");
    const driveOriginWarning = $("drive-origin-warning");
    const driveCurrentOrigin = $("drive-current-origin");

    let cachedDriveFiles = [];
    let autoDriveTimer = null;
    let isDriveSyncing = false;

    function formatBytes(bytes) {
      const n = Number(bytes || 0);
      if (!n) return "Doc";
      if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(2) + " MB";
      if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
      return `${n} B`;
    }

    function updateDriveUI() {
      const connected = drive.isConnected();
      const session = store.getActiveSession();

      driveClientIdInput.value = store.settings.driveClientId || "";
      driveAutoSyncToggle.checked = Boolean(store.settings.driveAutoSync);
      driveReadonlyToggle.checked = Boolean(store.settings.driveReadonly);

      const isFileProto = window.location.protocol === "file:";
      const isRawIp = /^\d{1,3}(?:\.\d{1,3}){3}$/.test(window.location.hostname || "");
      if (isFileProto) {
        driveOriginWarning.hidden = false;
        driveOriginWarning.innerHTML =
          '<strong>Serve over HTTP to link Google Drive:</strong> Google OAuth blocks <code>file://</code> pages. Run <code>python -m http.server 8000 --directory .\\ai-studio-turbo</code> and open <code>http://localhost:8000</code>.';
      } else if (isRawIp) {
        driveOriginWarning.hidden = false;
        driveOriginWarning.innerHTML =
          '<strong>Use <code>localhost</code> or HTTPS:</strong> Google OAuth does not allow raw IP origins like <code>' +
          Markdown.escapeHtml(window.location.origin) +
          '</code>. Open <code>http://localhost:' +
          Markdown.escapeHtml(window.location.port || "8000") +
          '</code> instead (or an HTTPS URL on phone).';
      } else {
        driveOriginWarning.hidden = true;
      }
      driveCurrentOrigin.textContent = isFileProto || isRawIp ? "http://localhost:8000" : window.location.origin;

      driveBtn.classList.toggle("connected", connected && !isDriveSyncing);
      driveBtn.classList.toggle("syncing", isDriveSyncing);
      if (isDriveSyncing) {
        driveBtnLabel.textContent = "Syncing…";
      } else if (connected && session?.driveFileId) {
        driveBtnLabel.textContent = "Saved";
      } else if (connected) {
        driveBtnLabel.textContent = "Drive ✓";
      } else {
        driveBtnLabel.textContent = "Drive";
      }

      driveStatusBadge.textContent = connected ? "Connected" : drive.hasExpiredSession() ? "Session expired" : "Disconnected";
      driveStatusBadge.classList.toggle("connected", connected);
      driveConnectBtn.hidden = connected;
      if (!driveConnectBtn.disabled) {
        driveConnectBtn.textContent = drive.hasExpiredSession() ? "Reconnect Drive" : "Connect Drive";
      }
      driveDisconnectBtn.hidden = !connected;
      driveSaveNowBtn.disabled = !connected || isDriveSyncing;
      driveRefreshBtn.disabled = !connected;

      if (connected && drive.user) {
        driveAccountName.textContent = drive.user.displayName || "Google Account";
        driveAccountSub.textContent = drive.user.emailAddress
          ? `Linked (${drive.user.emailAddress}) · Persisted across refreshes`
          : "Linked · Persisted across refreshes";
      } else if (drive.hasExpiredSession()) {
        driveAccountName.textContent = drive.user.displayName || "Google Account";
        driveAccountSub.textContent = `Token expired for ${drive.user.emailAddress} — click Reconnect Drive.`;
      } else {
        driveAccountName.textContent = "Not linked to Google Drive";
        driveAccountSub.textContent = 'Saves prompts to a "Google AI Studio" folder in your Drive.';
      }
    }

    function renderDriveFiles(files) {
      if (!drive.isConnected()) {
        driveFilesList.innerHTML =
          '<div class="drive-empty-msg">Connect Google Drive to browse, open, or attach prompts &amp; documents.</div>';
        return;
      }
      if (!files || files.length === 0) {
        const hasReadonly = drive.activeScope.includes("drive.readonly");
        driveFilesList.innerHTML = hasReadonly
          ? '<div class="drive-empty-msg">No matching files found in Google Drive. Click "Save current prompt to Drive" to create one.</div>'
          : '<div class="drive-empty-msg">No files created by this app yet. <strong>Tip:</strong> Toggle on <code>drive.readonly</code> above to see existing legacy Google AI Studio files in your Drive.</div>';
        return;
      }

      driveFilesList.innerHTML = files
        .map((f) => {
          const name = Markdown.escapeHtml(f.name);
          const modified = f.modifiedTime ? new Date(f.modifiedTime).toLocaleString() : "";
          const size = formatBytes(f.size);
          const canOpenAsPrompt =
            f.inStudioFolder ||
            f.mimeType === "application/json" ||
            f.mimeType === "application/vnd.google-makersuite.prompt" ||
            /\.json$/i.test(f.name);
          const tag = f.inStudioFolder ? "AI Studio · " : "";
          return `
            <div class="drive-file-row" data-drive-id="${Markdown.escapeHtml(f.id)}">
              <div class="drive-file-meta">
                <div class="drive-file-name" title="${name}">${name}</div>
                <div class="drive-file-sub">${tag}${size}${modified ? " · " + Markdown.escapeHtml(modified) : ""}</div>
              </div>
              <div class="drive-file-actions">
                ${canOpenAsPrompt ? `<button type="button" class="turn-action-btn" data-drive-open="${Markdown.escapeHtml(f.id)}">Open</button>` : ""}
                <button type="button" class="turn-action-btn" data-drive-attach="${Markdown.escapeHtml(f.id)}">Attach</button>
                ${
                  f.webViewLink
                    ? `<a class="turn-action-btn" href="${Markdown.escapeHtml(f.webViewLink)}" target="_blank" rel="noopener noreferrer">View</a>`
                    : ""
                }
              </div>
            </div>
          `;
        })
        .join("");
    }

    async function refreshDriveFiles() {
      if (!drive.isConnected()) {
        renderDriveFiles([]);
        return;
      }
      driveFilesList.innerHTML = '<div class="drive-empty-msg">Loading Google Drive files…</div>';
      try {
        cachedDriveFiles = await drive.listFiles(driveFilterInput.value);
        renderDriveFiles(cachedDriveFiles);
      } catch (err) {
        driveFilesList.innerHTML = `<div class="drive-empty-msg">${Markdown.escapeHtml(err.message)}</div>`;
      }
    }

    async function syncActiveSessionToDrive(silent = false) {
      if (!drive.isConnected() || isDriveSyncing) return;
      const session = store.getActiveSession();
      if (!session) return;

      isDriveSyncing = true;
      updateDriveUI();
      try {
        const result = await drive.saveSession(session, store.settings);
        session.driveFileId = result.id;
        session.driveSyncedAt = Date.now();
        store.scheduleSave(session, { skipAutoDrive: true });
        renderSessionList();
        if (!silent) {
          showToast(`Saved "${session.title}" to Google Drive`);
          if (!driveModal.hidden) refreshDriveFiles();
        }
      } catch (err) {
        if (!silent) showToast(err.message || "Google Drive sync failed");
      } finally {
        isDriveSyncing = false;
        updateDriveUI();
      }
    }

    // Debounced auto-sync to Drive when session changes
    store.onSessionDirty = (session) => {
      if (!drive.isConnected() || !store.settings.driveAutoSync) return;
      if (session.id !== store.activeSessionId) return;
      clearTimeout(autoDriveTimer);
      autoDriveTimer = setTimeout(() => {
        syncActiveSessionToDrive(true);
      }, 2200);
    };

    driveBtn.addEventListener("click", () => {
      driveModal.hidden = false;
      updateDriveUI();
      if (drive.isConnected()) refreshDriveFiles();
    });

    $("close-drive-modal").addEventListener("click", () => (driveModal.hidden = true));
    driveModal.addEventListener("click", (e) => {
      if (e.target === driveModal) driveModal.hidden = true;
    });

    driveClientIdInput.addEventListener("input", () => {
      store.settings.driveClientId = driveClientIdInput.value.trim();
      store.savePrefs();
    });

    driveAutoSyncToggle.addEventListener("change", () => {
      store.settings.driveAutoSync = driveAutoSyncToggle.checked;
      store.savePrefs();
    });

    driveReadonlyToggle.addEventListener("change", async () => {
      store.settings.driveReadonly = driveReadonlyToggle.checked;
      store.savePrefs();
      if (drive.isConnected() && driveReadonlyToggle.checked && !drive.activeScope.includes("drive.readonly")) {
        try {
          await drive.connect({
            clientId: store.settings.driveClientId,
            includeReadonly: true,
          });
          updateDriveUI();
          await refreshDriveFiles();
          showToast("Enabled legacy Drive file browsing");
        } catch (err) {
          showToast(err.message || "Could not grant Drive read access");
        }
      }
    });

    driveConnectBtn.addEventListener("click", async () => {
      driveConnectBtn.disabled = true;
      driveConnectBtn.textContent = "Connecting…";
      try {
        await drive.connect({
          clientId: store.settings.driveClientId,
          includeReadonly: store.settings.driveReadonly,
        });
        showToast("Connected to Google Drive");
        updateDriveUI();
        await refreshDriveFiles();
      } catch (err) {
        showToast(err.message || "Could not connect to Google Drive");
      } finally {
        driveConnectBtn.disabled = false;
        driveConnectBtn.textContent = "Connect Drive";
        updateDriveUI();
      }
    });

    driveDisconnectBtn.addEventListener("click", () => {
      drive.disconnect();
      cachedDriveFiles = [];
      updateDriveUI();
      renderDriveFiles([]);
      showToast("Disconnected from Google Drive");
    });

    driveSaveNowBtn.addEventListener("click", () => syncActiveSessionToDrive(false));
    driveRefreshBtn.addEventListener("click", refreshDriveFiles);

    let driveFilterTimer = null;
    driveFilterInput.addEventListener("input", () => {
      clearTimeout(driveFilterTimer);
      driveFilterTimer = setTimeout(refreshDriveFiles, 250);
    });

    driveFilesList.addEventListener("click", async (e) => {
      const openBtn = e.target.closest("[data-drive-open]");
      const attachBtn = e.target.closest("[data-drive-attach]");
      const fileId = openBtn?.dataset.driveOpen || attachBtn?.dataset.driveAttach;
      if (!fileId) return;
      const file = cachedDriveFiles.find((f) => f.id === fileId);
      if (!file) return;

      const btn = openBtn || attachBtn;
      const prevLabel = btn.textContent;
      btn.textContent = "Loading…";
      btn.disabled = true;

      try {
        const rawText = await drive.downloadFileText(file);
        if (openBtn) {
          const parsed = DriveFormat.parsePromptPayload(rawText, file.name);
          if (!parsed) {
            showToast("Not a recognized prompt JSON — use Attach to add as context");
            return;
          }
          if (isStreaming) activeAbort?.abort();
          store.importSession(parsed, { driveFileId: file.id, driveSyncedAt: Date.now() });
          syncWorkspace({ scrollToBottom: true });
          updateDriveUI();
          driveModal.hidden = true;
          showToast(`Opened "${parsed.title}" from Google Drive`);
        } else if (attachBtn) {
          pendingAttachments.push({
            id: "att_" + Math.random().toString(36).slice(2, 8),
            name: `Drive: ${file.name}`,
            text: `\`\`\`\n// Google Drive file: ${file.name}\n${rawText}\n\`\`\``,
            tokens: Markdown.estimateTokensFast(rawText),
          });
          renderAttachments();
          driveModal.hidden = true;
          showToast(`Attached "${file.name}" from Drive (${formatCompactNumber(Markdown.estimateTokensFast(rawText))} tok)`);
        }
      } catch (err) {
        showToast(err.message || "Failed to load Drive file");
      } finally {
        btn.textContent = prevLabel;
        btn.disabled = false;
      }
    });

    // Offline / Local JSON Export & Import (compatible with official AI Studio Drive files!)
    $("export-json-btn").addEventListener("click", () => {
      const session = store.getActiveSession();
      const json = DriveFormat.serializeSession(session, store.settings);
      const blob = new Blob([json], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${(session.title || "prompt").replace(/[\\/:*?"<>|]/g, "_")}.aistudio.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast("Exported prompt JSON");
    });

    $("import-json-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      try {
        const text = await file.text();
        const parsed = DriveFormat.parsePromptPayload(text, file.name);
        if (!parsed) {
          showToast("Unrecognized JSON format (expected AI Studio prompt JSON)");
          return;
        }
        if (isStreaming) activeAbort?.abort();
        store.importSession(parsed);
        syncWorkspace({ scrollToBottom: true });
        driveModal.hidden = true;
        showToast(`Imported "${parsed.title}" (${parsed.turns.length} turns)`);
      } catch (err) {
        showToast(err.message || "Failed to import JSON");
      }
    });

    /* ----------------------------------------------------------------------
       Live FPS Telemetry Loop (zero DOM churn — updates twice per second)
       ---------------------------------------------------------------------- */
    let frames = 0;
    let lastFpsSample = performance.now();
    function tickFps(now) {
      frames++;
      const dt = now - lastFpsSample;
      if (dt >= 500) {
        const fps = Math.min(240, Math.round((frames * 1000) / dt));
        if (!perfHud.hidden) {
          hudFps.textContent = String(fps);
          fpsDot.classList.toggle("warn", fps < 50 && fps >= 30);
          fpsDot.classList.toggle("bad", fps < 30);
        }
        frames = 0;
        lastFpsSample = now;
      }
      requestAnimationFrame(tickFps);
    }
    requestAnimationFrame(tickFps);

    // Initial hydrate
    syncSettingsUI();
    syncWorkspace({ scrollToBottom: true });
    updateDriveUI();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})(window);
