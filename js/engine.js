/* ==========================================================================
   js/engine.js
   - Streaming LLM Engine:
     1) Zero-latency Built-in Gemini Simulator (with Thinking traces, Markdown,
        code blocks, tables, and JSON structured output)
     2) Optional Live Gemini API SSE streaming when API key is provided
   - High-speed Stress-Test Generator (+100/+1000 turns, +500k/+1M tokens, 200k-char turn)
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  function sleep(ms, signal) {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException("Aborted", "AbortError"));
        return;
      }
      const id = setTimeout(resolve, ms);
      signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(id);
          reject(new DOMException("Aborted", "AbortError"));
        },
        { once: true }
      );
    });
  }

  function buildSimulatedReply(prompt, session, settings, emberMeta = null) {
    const p = (prompt || "").toLowerCase();
    const totalTurns = session.turns.length;
    const totalTokens = session.totalTokens.toLocaleString();
    const emberNote = emberMeta
      ? `\nEmber v5 Memory [${emberMeta.backendUsed}]: ${emberMeta.fullTokens.toLocaleString()} -> ${emberMeta.sentTokens.toLocaleString()} tok (${emberMeta.savingsRatio.toFixed(1)}x compression, ${emberMeta.queryMs.toFixed(2)} ms | ${emberMeta.stats.numPages} concept pages, ${emberMeta.stats.numFacts} ledger facts, ${emberMeta.retrievedCount} retrieved scenes).`
      : "";

    if (settings.structuredOutput) {
      return {
        thought: `User requested a response with Structured Output (JSON) enabled.\nCurrent context: ${totalTurns} turns (${totalTokens} tokens).${emberNote}\nFormatting response strictly as valid JSON schema.`,
        content: [
          "```json",
          JSON.stringify(
            {
              model: settings.model,
              status: "ok",
              contextSummary: {
                turnsInWindow: totalTurns,
                estimatedTokens: session.totalTokens,
                virtualized: true,
                emberMemory: emberMeta
                  ? {
                      enabled: true,
                      backend: emberMeta.backendUsed,
                      sentTokens: emberMeta.sentTokens,
                      savedTokens: emberMeta.savedTokens,
                      savingsRatio: Number(emberMeta.savingsRatio.toFixed(2)),
                      queryMs: Number(emberMeta.queryMs.toFixed(2)),
                      factsTracked: emberMeta.stats.numFacts,
                      retrievedScenes: emberMeta.retrievedCount,
                    }
                  : { enabled: false },
              },
              answer: `Processed your prompt ("${prompt.slice(0, 80)}${prompt.length > 80 ? "..." : ""}") with zero DOM lag.`,
              highlights: [
                "O(log N) Fenwick-tree virtual scroll offset resolution",
                "Ember v5 concept-page + Fact Ledger context compression",
                "Automatic mega-message chunking for 200k+ char turns",
              ],
            },
            null,
            2
          ),
          "```",
        ].join("\n"),
      };
    }

    if (p.includes("fenwick") || p.includes("virtual") || p.includes("lag") || p.includes("architecture")) {
      return {
        thought: `Analyzing the user's question about dynamic-height virtual scrolling.${emberNote}\nKey architectural pillars to cover:\n1. Why naive chat DOMs collapse past ~50k tokens.\n2. Fenwick Tree (Binary Indexed Tree) for O(log N) prefix sums & binary lifting.\n3. Mega-message chunking so single huge turns don't break virtualization.\n4. ResizeObserver + anchor compensation to stop scroll jump.`,
        content: `### Why Fenwick Trees Keep Long-Context AI UIs at 60 FPS

When a conversation reaches **500k–2M tokens**, standard chat UIs stall because every scroll or keystroke forces the browser to lay out tens of thousands of DOM nodes.

#### Core Architecture Used in This Workspace
1. **Windowed DOM Mounting**: Only the visible blocks plus a small overscan buffer (typically \`10–25\` nodes) exist in the DOM at any moment.
2. **Fenwick Tree (Binary Indexed Tree)**: Stores dynamic measured heights for every virtual block so both *top offset* and *scroll-position lookup* run in **O(log N)**:

\`\`\`javascript
// O(log N) binary lifting: find the first block at a given scrollTop
function findIndexAtOffset(tree, size, targetPx) {
  let pos = 0, acc = 0, bit = 1;
  while ((bit << 1) <= size) bit <<= 1;
  while (bit > 0) {
    const next = pos + bit;
    if (next <= size && acc + tree[next] <= targetPx) {
      acc += tree[next];
      pos = next;
    }
    bit >>= 1;
  }
  return Math.min(pos, size - 1);
}
\`\`\`

3. **Mega-Message Chunking**: Even if you paste a **200,000-character log** into a single turn, it is automatically sliced on safe Markdown/fence boundaries into \`2.4 KB\` virtual blocks.
4. **O(1) Incremental Token Accounting**: Each turn caches its token count on creation/edit instead of re-scanning the entire history on every keystroke.

> Right now this session has **${totalTurns} turns** (~**${totalTokens} tokens**). Try clicking **+1M Tokens** in the Stress Lab on the left and watch the DOM counter in the top HUD stay tiny!`,
      };
    }

    if (p.includes("table") || p.includes("benchmark") || p.includes("c++") || p.includes("rust")) {
      return {
        thought: `Preparing a structured comparison table and benchmark snippet covering C++, Rust, and TypeScript parsing throughput.${emberNote}`,
        content: `### High-Throughput Parser Comparison

| Language | Throughput (MB/s) | Memory Control | SIMD Ergonomics | Typical Use Case |
| --- | --- | --- | --- | --- |
| **C++23** | 1,800 – 3,200 | Manual / RAII | Intrinsics & \`std::simd\` | Compilers, engines, HFT |
| **Rust** | 1,600 – 3,000 | Ownership / Borrow | \`std::simd\` / crates | Safe systems, CLI tools |
| **TypeScript (V8)** | 220 – 480 | GC (Generational) | Limited (WASM bridge) | Web UIs, virtualized editors |

#### Minimal C++ Byte-Scanner Snippet

\`\`\`cpp
#include <cstddef>
#include <string_view>

size_t count_newlines(std::string_view buf) {
    size_t lines = 0;
    for (char c : buf) {
        lines += static_cast<size_t>(c == '\\n');
    }
    return lines;
}
\`\`\`

Notice how both the table and syntax-highlighted code block are compiled once and stored in the **LRU Markdown cache**, so scrolling past them later costs **0 ms** of parsing.`,
      };
    }

    const toolsActive = [];
    if (settings.grounding) toolsActive.push("Google Search Grounding");
    if (settings.codeExecution) toolsActive.push("Code Execution");

    let emberSection = "";
    if (emberMeta) {
      const isToolMode = emberMeta.deliveryMode === "tool";
      const calls = Array.isArray(emberMeta.toolCalls) ? emberMeta.toolCalls : [];
      const hitLines = (emberMeta.retrievedHits || [])
        .slice(0, 3)
        .map(
          (h, i) =>
            `  ${i + 1}. **Turn ${h.turnIndex + 1}** (\`score=${Number(h.score || 0).toFixed(2)}\`, \`sem=${Number(h.semCos || 0).toFixed(2)}\`, \`lex=${Number(h.lexNorm || 0).toFixed(2)}\`) — _"${String(h.text || "").replace(/\s+/g, " ").slice(0, 110)}…"_`
        )
        .join("\n");
      const ledgerPreview = emberMeta.ledgerText
        ? `\n- **Active Fact Ledger (${emberMeta.stats.numFacts} tracked)**:\n${emberMeta.ledgerText
            .split("\n")
            .slice(0, 4)
            .map((l) => `  ${l}`)
            .join("\n")}`
        : "";
      const modeHeader = isToolMode
        ? `Ember v5 On-Demand Tool Mode (${emberMeta.backendUsed} · ${calls.length} tool call${calls.length === 1 ? "" : "s"})`
        : `Ember v5 Native Feed Active (${emberMeta.backendUsed})`;
      const toolSummaryLine = isToolMode
        ? calls.length > 0
          ? `\n- **On-Demand Tool Calls**: ${calls.map((c) => `\`${c.name}\` (${c.summary})`).join(" · ")}`
          : `\n- **On-Demand Decision**: Prompt self-contained — skipped memory lookup (**0 memory tokens injected**)`
        : "";
      emberSection = `\n#### ${modeHeader}\n- **Payload sent to model**: **${emberMeta.sentTokens.toLocaleString()} tok** out of **${emberMeta.fullTokens.toLocaleString()} tok** (**${emberMeta.savingsRatio.toFixed(1)}×** token reduction, saved **${emberMeta.savedTokens.toLocaleString()} tok** in **${emberMeta.queryMs.toFixed(2)} ms**)\n- **Concept Store**: ${emberMeta.stats.numPages.toLocaleString()} INT8 pages (${(emberMeta.stats.vectorBytes / 1024).toFixed(1)} KB · **${Math.round(emberMeta.stats.kvCompressionRatio).toLocaleString()}×** smaller than FP16 KV-cache)${toolSummaryLine}${ledgerPreview}${hitLines ? `\n- **Retrieved Archive Scenes**:\n${hitLines}` : ""}\n`;
    }

    return {
      thought: `Reviewing conversation context (${totalTurns} turns, ~${totalTokens} tokens).${emberNote}\nModel: ${settings.model} | Temperature: ${settings.temperature} | Top-P: ${settings.topP}.\nFormulating a clear, structured response.`,
      content: `### Response (${settings.model})

I received your prompt across a **${totalTokens}-token** active context window (${totalTurns} turns).

- **Prompt summary**: \`${prompt.trim().slice(0, 120)}${prompt.length > 120 ? "..." : ""}\`
- **Sampling**: \`temp=${settings.temperature}\`, \`topP=${settings.topP}\`, \`maxOutput=${settings.maxOutputTokens}\`
${toolsActive.length ? `- **Enabled tools**: ${toolsActive.join(", ")}\n` : ""}${session.systemInstruction ? `- **System instruction active**: _"${session.systemInstruction.slice(0, 90)}${session.systemInstruction.length > 90 ? "..." : ""}"_\n` : ""}${emberSection}
#### Live Performance Verification
1. Click **Ember** in the top bar to inspect live concept pages, the **World-State Fact Ledger**, and exact API payloads.
2. Open the **Stress Lab** on the left to inject **+1,000 turns** or **+1M tokens**, then ask about any earlier turn to watch Ember v5 compress the prompt down to ~**${Number(settings.emberBudgetTokens || 6000).toLocaleString()} tok**.
3. Want real Gemini responses? Paste your Gemini API key in **Run settings → API Connection** (stored only in your browser).`,
    };
  }

  /**
   * Streams tokens from either the real Gemini API (if API key provided)
   * or the built-in zero-latency simulator.
   */
  async function streamResponse({ session, settings, signal, onUpdate, onEmberMeta }) {
    const apiKey = (settings.apiKey || "").trim();
    if (apiKey) {
      return streamGeminiAPI({ session, settings, apiKey, signal, onUpdate, onEmberMeta });
    }
    return streamSimulator({ session, settings, signal, onUpdate, onEmberMeta });
  }

  function usesThinkingBudget(model) {
    return /gemini-2\.5/i.test(model || "");
  }

  function buildThinkingConfig(settings) {
    if (usesThinkingBudget(settings.model)) {
      const budget = settings.setThinkingBudget ? Number(settings.thinkingBudget || 0) : -1;
      const cfg = { thinkingBudget: budget };
      if (budget !== 0 && settings.includeThoughts) {
        cfg.includeThoughts = true;
      }
      return cfg;
    }
    const cfg = {
      thinkingLevel: (settings.thinkingLevel || "high").toUpperCase(),
    };
    if (settings.includeThoughts) {
      cfg.includeThoughts = true;
    }
    return cfg;
  }

  function shouldSimulatorCallEmber(promptText, emberMeta) {
    if (!emberMeta || emberMeta.deliveryMode !== "tool") return false;
    if ((emberMeta.evictedTurnCount || 0) <= 0 && (emberMeta.stats?.numFacts || 0) <= 0) return false;
    const p = String(promptText || "").toLowerCase();
    return /\b(remember|earlier|before|previous|earlier turn|turn \d+|what did|who |name of|told you|discussed|fact|ledger|archive|history|earlier chat|recall|friend|earlier scene|first turn|last time)\b/.test(
      p
    );
  }

  async function streamSimulator({ session, settings, signal, onUpdate, onEmberMeta }) {
    let emberMeta = null;
    let pack = null;
    if (settings.emberEnabled && AIStudio.EmberMemory) {
      pack = await AIStudio.EmberMemory.buildCompressedContext({ session, settings, signal });
      emberMeta = pack.meta;
      if (typeof onEmberMeta === "function") onEmberMeta(emberMeta);
    }

    const lastUser = [...session.turns].reverse().find((t) => t.role === "user");
    const promptText = lastUser ? lastUser.content : "";
    const tc = buildThinkingConfig(settings);
    const canThink = tc.includeThoughts && tc.thinkingBudget !== 0;

    let thoughtSoFar = "";
    let contentSoFar = "";

    // In On-Demand Tool mode, demonstrate the thinking model deciding whether to invoke Ember!
    let simToolTrace = "";
    if (emberMeta && emberMeta.deliveryMode === "tool" && pack) {
      if (shouldSimulatorCallEmber(promptText, emberMeta)) {
        const res = await AIStudio.EmberMemory.executeToolCall({
          name: "ember_search_memory",
          args: { query: promptText.slice(0, 180), top_k: settings.emberTopK || 4 },
          session,
          settings,
          firstHotTurnIdx: pack.firstHotTurnIdx,
          signal,
        });
        emberMeta.toolCalls.push({
          name: res.name,
          args: res.args,
          summary: res.summary,
          queryMs: res.queryMs,
        });
        emberMeta.retrievedHits = res.hits || [];
        emberMeta.retrievedCount = emberMeta.retrievedHits.length;
        emberMeta.ledgerText = res.ledgerText || emberMeta.ledgerText;
        emberMeta.queryMs = (emberMeta.queryMs || 0) + res.queryMs;
        emberMeta.backendUsed = `On-Demand Tool · ${res.backendUsed}`;
        const toolToks = Math.ceil(JSON.stringify(res.responsePayload || {}).length / 3.8);
        emberMeta.memoryBlockTokens = (emberMeta.memoryBlockTokens || 0) + toolToks;
        emberMeta.sentTokens = (emberMeta.sentTokens || 0) + toolToks;
        emberMeta.savedTokens = Math.max(0, emberMeta.fullTokens - emberMeta.sentTokens);
        emberMeta.savingsRatio =
          emberMeta.sentTokens > 0 && emberMeta.fullTokens > emberMeta.sentTokens
            ? emberMeta.fullTokens / emberMeta.sentTokens
            : 1.0;
        if (typeof onEmberMeta === "function") onEmberMeta(emberMeta);
        simToolTrace = `\n⚡ [Ember On-Demand Tool] ember_search_memory(query="${promptText.slice(0, 80)}") → ${res.summary}\n`;
      } else if ((emberMeta.evictedTurnCount || 0) > 0) {
        simToolTrace = `\n⚡ [Ember On-Demand Mode] Self-contained prompt — skipped ember_search_memory (0 extra memory tokens injected).\n`;
      }
    }

    const reply = buildSimulatedReply(promptText, session, settings, emberMeta);

    // Stream thinking trace first if includeThoughts is enabled and budget != 0
    if (canThink && reply.thought) {
      const modeLabel = tc.thinkingLevel
        ? `thinkingLevel=${tc.thinkingLevel.toLowerCase()}`
        : `thinkingBudget=${tc.thinkingBudget === -1 ? "dynamic (-1)" : tc.thinkingBudget}`;
      const fullThought = `[${settings.model} · ${modeLabel}]${simToolTrace}\n${reply.thought}`;
      const thoughtChunks = fullThought.match(/.{1,14}/gs) || [];
      for (let i = 0; i < thoughtChunks.length; i++) {
        await sleep(14, signal);
        thoughtSoFar += thoughtChunks[i];
        onUpdate({ thought: thoughtSoFar, content: contentSoFar });
      }
    }

    // Stream answer tokens smoothly
    const contentChunks = reply.content.match(/.{1,18}/gs) || [];
    for (let i = 0; i < contentChunks.length; i++) {
      await sleep(12, signal);
      contentSoFar += contentChunks[i];
      onUpdate({ thought: thoughtSoFar, content: contentSoFar });
    }
  }

  async function streamGeminiAPI({ session, settings, apiKey, signal, onUpdate, onEmberMeta }) {
    let contents = [];
    let systemText = (session.systemInstruction || "").trim();
    let emberPack = null;

    if (settings.emberEnabled && AIStudio.EmberMemory) {
      emberPack = await AIStudio.EmberMemory.buildCompressedContext({ session, settings, signal });
      contents = emberPack.contents;
      systemText = emberPack.systemInstruction;
      if (typeof onEmberMeta === "function") onEmberMeta(emberPack.meta);
    } else {
      for (let i = 0; i < session.turns.length; i++) {
        const t = session.turns[i];
        if (t.streaming) continue;
        contents.push({
          role: t.role === "user" ? "user" : "model",
          parts: [{ text: t.content }],
        });
      }
    }

    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
      settings.model
    )}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`;

    const workingContents = contents.slice();
    const emberTools = emberPack?.tools && emberPack.tools.length > 0 ? emberPack.tools : [];
    const maxRounds = emberTools.length > 0 ? 5 : 1;

    let contentSoFar = "";
    let thoughtSoFar = "";
    const collectedToolEvidence = [];

    for (let round = 0; round < maxRounds; round++) {
      const body = {
        contents: workingContents,
        generationConfig: {
          temperature: settings.temperature,
          topP: settings.topP,
          maxOutputTokens: settings.maxOutputTokens,
          thinkingConfig: buildThinkingConfig(settings),
        },
      };

      if (systemText) {
        body.systemInstruction = {
          parts: [{ text: systemText }],
        };
      }

      if (emberTools.length > 0) {
        body.tools = [{ functionDeclarations: emberTools }];
        if (round === maxRounds - 1) {
          body.toolConfig = { functionCallingConfig: { mode: "NONE" } };
        }
      }

      if (settings.structuredOutput && emberTools.length === 0) {
        body.generationConfig.responseMimeType = "application/json";
      }

      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => res.statusText);
        throw new Error(`Gemini API ${res.status}: ${errText.slice(0, 220)}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      const roundModelParts = [];
      const roundFunctionCalls = [];

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr || jsonStr === "[DONE]") continue;
          try {
            const parsed = JSON.parse(jsonStr);
            const parts = parsed?.candidates?.[0]?.content?.parts || [];
            for (const part of parts) {
              // Preserve exact raw parts (including thoughtSignature & functionCall) for Gemini Thinking tool turns!
              if (part.functionCall) {
                roundModelParts.push(part);
                roundFunctionCalls.push(part.functionCall);
              } else if (part.thought && part.text) {
                thoughtSoFar += part.text;
                if (part.thoughtSignature) roundModelParts.push(part);
              } else if (part.thoughtSignature) {
                roundModelParts.push(part);
              } else if (part.text) {
                contentSoFar += part.text;
                roundModelParts.push(part);
              }
            }
            onUpdate({ thought: thoughtSoFar, content: contentSoFar });
          } catch {
            // Ignore partial/malformed SSE chunk
          }
        }
      }

      // If no Ember function call was requested, generation is complete!
      if (roundFunctionCalls.length === 0 || !emberPack || !AIStudio.EmberMemory) {
        break;
      }

      // Execute each requested on-demand Ember v5 tool call locally in the browser
      const fnResponseParts = [];
      for (const fc of roundFunctionCalls) {
        const fnName = fc.name;
        const fnArgs = fc.args || {};
        const argPreview = fnArgs.query
          ? `query="${String(fnArgs.query).slice(0, 80)}"`
          : Array.isArray(fnArgs.terms)
          ? `terms=[${fnArgs.terms.slice(0, 4).join(", ")}]`
          : fnArgs.turn_number
          ? `turn=${fnArgs.turn_number}`
          : "";
        const execRes = await AIStudio.EmberMemory.executeToolCall({
          name: fnName,
          args: fnArgs,
          session,
          settings,
          firstHotTurnIdx: emberPack.firstHotTurnIdx,
          signal,
        });

        thoughtSoFar += `${thoughtSoFar && !thoughtSoFar.endsWith("\n") ? "\n" : ""}⚡ [Ember Tool] ${fnName}(${argPreview}) → ${execRes.summary}\n`;
        onUpdate({ thought: thoughtSoFar, content: contentSoFar });

        // Update Ember meta telemetry live
        const meta = emberPack.meta;
        meta.toolCalls = meta.toolCalls || [];
        meta.toolCalls.push({
          name: fnName,
          args: fnArgs,
          summary: execRes.summary,
          queryMs: execRes.queryMs,
        });
        if (execRes.hits && execRes.hits.length > 0) {
          const seenPages = new Set((meta.retrievedHits || []).map((h) => h.pageId ?? `${h.turnIndex}:${h.text.slice(0, 32)}`));
          for (const h of execRes.hits) {
            const key = h.pageId ?? `${h.turnIndex}:${h.text.slice(0, 32)}`;
            if (!seenPages.has(key)) {
              seenPages.add(key);
              meta.retrievedHits.push(h);
            }
          }
          meta.retrievedCount = meta.retrievedHits.length;
        }
        if (execRes.ledgerText && !meta.ledgerText) {
          meta.ledgerText = execRes.ledgerText;
          meta.ledgerTokens = Math.ceil(execRes.ledgerText.length / 3.8);
        }
        meta.queryMs = (meta.queryMs || 0) + (execRes.queryMs || 0);
        if (execRes.backendUsed && fnName === "ember_search_memory") {
          meta.backendUsed = `On-Demand Tool · ${execRes.backendUsed}`;
        }
        const respTokens = Math.ceil(JSON.stringify(execRes.responsePayload || {}).length / 3.8);
        meta.memoryBlockTokens = (meta.memoryBlockTokens || 0) + respTokens;
        meta.sentTokens = (meta.sentTokens || 0) + respTokens;
        meta.savedTokens = Math.max(0, meta.fullTokens - meta.sentTokens);
        meta.savingsRatio =
          meta.sentTokens > 0 && meta.fullTokens > meta.sentTokens ? meta.fullTokens / meta.sentTokens : 1.0;
        if (typeof onEmberMeta === "function") onEmberMeta(meta);

        if (execRes.responsePayload) {
          collectedToolEvidence.push(`[${fnName}]\n${JSON.stringify(execRes.responsePayload).slice(0, 6000)}`);
        }
        fnResponseParts.push({
          functionResponse: {
            name: fnName,
            response: round === maxRounds - 2
              ? { ...(execRes.responsePayload || {}), budget_notice: "Final tool round reached. Answer directly next." }
              : execRes.responsePayload,
          },
        });
      }

      workingContents.push({ role: "model", parts: roundModelParts });
      workingContents.push({ role: "user", parts: fnResponseParts });
    }

    // Bulletproof fallback: if Gemini still returned a functionCall on the final round with empty visible text,
    // run one clean text-only synthesis call without tools so the user NEVER sees a blank reply!
    if (!contentSoFar.trim() && collectedToolEvidence.length > 0 && emberTools.length > 0) {
      const evText = collectedToolEvidence.join("\n\n").slice(0, 28000);
      const fbContents = contents.slice();
      const lastUser = fbContents[fbContents.length - 1];
      if (lastUser && lastUser.role === "user" && Array.isArray(lastUser.parts)) {
        fbContents[fbContents.length - 1] = {
          role: "user",
          parts: [
            ...lastUser.parts,
            { text: `\n\n[Ember v5 Retrieved Evidence]\n${evText}\n[End Evidence — Provide your complete response now.]` },
          ],
        };
      }
      const fbBody = {
        contents: fbContents,
        generationConfig: {
          temperature: Number(settings.temperature),
          topP: Number(settings.topP),
          maxOutputTokens: Number(settings.maxOutputTokens),
        },
      };
      if (effectiveSystemInstruction) {
        fbBody.systemInstruction = { parts: [{ text: effectiveSystemInstruction }] };
      }
      const fbRes = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(fbBody),
        signal,
      });
      if (fbRes.ok && fbRes.body) {
        const reader = fbRes.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const jsonStr = line.slice(5).trim();
            if (!jsonStr || jsonStr === "[DONE]") continue;
            try {
              const payload = JSON.parse(jsonStr);
              const parts = payload?.candidates?.[0]?.content?.parts || [];
              for (const part of parts) {
                if (part.thought && part.text) thoughtSoFar += part.text;
                else if (part.text) contentSoFar += part.text;
              }
              onUpdate({ thought: thoughtSoFar, content: contentSoFar });
            } catch {}
          }
        }
      }
    }
  }

  /* ========================================================================
     Stress-Test Payload Generator
     ======================================================================== */
  const SAMPLE_TOPICS = [
    "distributed consensus & Raft log compaction",
    "lock-free ring buffers in C++23",
    "SIMD vectorized JSON tokenization",
    "WebGPU compute shaders for matrix multiplication",
    "B+ tree page splits and MVCC snapshots",
    "incremental garbage collection pause elimination",
    "HTTP/3 QUIC congestion control tuning",
    "KV-cache quantization for 2M-token LLM inference",
  ];

  function makeSyntheticTurnPair(idx, targetCharsPerModel) {
    const topic = SAMPLE_TOPICS[idx % SAMPLE_TOPICS.length];
    const userContent = `Turn #${idx + 1}: Analyze **${topic}** under extreme memory pressure and summarize key latency trade-offs.`;

    const baseParagraph = `When optimizing **${topic}** at scale (batch #${idx + 1}), keeping memory accesses cache-aligned prevents L2/L3 thrashing and eliminates tail-latency spikes. By bounding working-set allocations and amortizing metadata updates into O(log N) prefix trees, throughput stays flat even as context depth grows by 100x.\n\n`;

    const codeBlock =
      "```cpp\n" +
      `// Benchmark kernel #${idx + 1} — ${topic}\n` +
      `struct Metric_${idx + 1} {\n` +
      `    size_t processed_tokens = ${(idx + 1) * 1024};\n` +
      `    double frame_ms = 2.4;\n` +
      `};\n` +
      "```\n\n";

    let modelContent = `### Analysis #${idx + 1}: ${topic}\n\n${baseParagraph}${codeBlock}`;
    while (modelContent.length < targetCharsPerModel) {
      modelContent += `- **Observation ${modelContent.length}**: ${baseParagraph}`;
    }

    return [
      { role: "user", content: userContent },
      {
        role: "model",
        thought: `Evaluating turn #${idx + 1} on ${topic}. Checking memory layout, cache locality, and asymptotic complexity.`,
        content: modelContent,
      },
    ];
  }

  function generateStressTurns(mode) {
    const out = [];
    if (mode === "turns-100") {
      for (let i = 0; i < 50; i++) {
        out.push(...makeSyntheticTurnPair(i, 650));
      }
    } else if (mode === "turns-1000") {
      for (let i = 0; i < 500; i++) {
        out.push(...makeSyntheticTurnPair(i, 620));
      }
    } else if (mode === "tokens-500k") {
      // ~500,000 tokens ≈ 1,925,000 chars -> ~220 pairs of ~8.7k chars each
      for (let i = 0; i < 220; i++) {
        out.push(...makeSyntheticTurnPair(i, 8500));
      }
    } else if (mode === "tokens-1m") {
      // ~1,000,000 tokens ≈ 3,850,000 chars -> ~400 pairs of ~9.4k chars each
      for (let i = 0; i < 400; i++) {
        out.push(...makeSyntheticTurnPair(i, 9400));
      }
    } else if (mode === "mega-msg") {
      // Single gigantic 200,000-character message (~52k tokens)
      const sections = [];
      sections.push("# Massive Single-Turn Context Dump (200,000+ Characters)\n");
      sections.push(
        "> This entire message lives in **one single turn**, yet the Mega-Message Chunker slices it into ~2.4 KB virtual blocks so scrolling through it stays locked at 60 FPS.\n"
      );
      let len = 250;
      let sec = 1;
      while (len < 200000) {
        const chunk =
          `\n## Log Segment #${sec}\n` +
          `Timestamp: \`2026-12-02T12:${String(sec % 60).padStart(2, "0")}:00Z\` | Worker: \`node-${sec % 16}\` | Latency: \`${(1.2 + (sec % 9) * 0.3).toFixed(1)}ms\`\n\n` +
          "```javascript\n" +
          `const segment_${sec} = { id: ${sec}, status: "ok", tokens: ${sec * 320}, virtualized: true };\n` +
          "```\n" +
          `Detailed telemetry trace for segment ${sec}: buffer utilization steady at 42%, zero GC pauses detected, Fenwick tree prefix sum updated in O(log N) time with zero full-document reflow.\n`;
        sections.push(chunk);
        len += chunk.length;
        sec++;
      }
      out.push({
        role: "user",
        content: sections.join(""),
      });
    }
    return out;
  }

  async function fetchAvailableModels(apiKey) {
    const key = (apiKey || "").trim();
    if (!key) {
      throw new Error("Enter a Gemini API key in API Connection first to fetch live models.");
    }
    const url = `https://generativelanguage.googleapis.com/v1beta/models?pageSize=100&key=${encodeURIComponent(key)}`;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Model list request failed (${res.status}).`);
    }
    const data = await res.json();
    const models = (data.models || [])
      .filter(
        (m) =>
          Array.isArray(m.supportedGenerationMethods) &&
          m.supportedGenerationMethods.includes("generateContent")
      )
      .map((m) => ({
        id: String(m.name || "").replace(/^models\//, ""),
        displayName: m.displayName || String(m.name || "").replace(/^models\//, ""),
        inputTokenLimit: Number(m.inputTokenLimit || 1048576),
      }))
      .filter((m) => m.id);

    // Put newest Gemini 4 / 3 / 2.5 models first
    models.sort((a, b) => b.id.localeCompare(a.id));
    return models;
  }

  AIStudio.Engine = {
    streamResponse,
    generateStressTurns,
    fetchAvailableModels,
    usesThinkingBudget,
    buildThinkingConfig,
  };
})(window);
