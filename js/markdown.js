/* ==========================================================================
   js/markdown.js
   - XSS-safe, zero-dependency Markdown renderer + lightweight highlighter
   - Bounded LRU HTML cache to eliminate repeat parsing during scrolling
   - Smart Mega-Message Chunker (splits giant single turns into ~2.4KB blocks)
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const CACHE_LIMIT = 600;
  const htmlCache = new Map();

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightCode(rawCode, lang) {
    const escaped = escapeHtml(rawCode);
    const l = (lang || "").toLowerCase();
    if (!l || l === "text" || l === "txt" || l === "plain") {
      return escaped;
    }

    // Single-pass token regex avoids nested span corruption
    const tokenRegex =
      /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b(?:const|let|var|function|return|if|else|for|while|class|new|async|await|import|export|from|try|catch|throw|switch|case|break|continue|def|self|None|True|False|struct|template|typename|auto|public|private|namespace|using|include|fn|mut|pub|impl|match|enum|interface|type|extends|implements)\b|\b(?:int|float|double|void|bool|string|number|boolean|size_t|uint32_t|int64_t|Promise|Array|Map|Set|Vec|String|Result|Option)\b|\b\d+(?:\.\d+)?\b)/g;

    return escaped.replace(tokenRegex, (match) => {
      if (match.startsWith("//") || match.startsWith("/*") || (match.startsWith("#") && l === "python")) {
        return `<span class="syn-com">${match}</span>`;
      }
      if (match.startsWith('"') || match.startsWith("'") || match.startsWith("`")) {
        return `<span class="syn-str">${match}</span>`;
      }
      if (/^\d/.test(match)) {
        return `<span class="syn-num">${match}</span>`;
      }
      if (/^(?:int|float|double|void|bool|string|number|boolean|size_t|uint32_t|int64_t|Promise|Array|Map|Set|Vec|String|Result|Option)$/.test(match)) {
        return `<span class="syn-type">${match}</span>`;
      }
      return `<span class="syn-kw">${match}</span>`;
    });
  }

  function renderInline(text) {
    let out = escapeHtml(text);

    // Inline code first (protect content inside backticks)
    const codeSlots = [];
    out = out.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codeSlots.push(`<code class="inline-code">${code}</code>`) - 1;
      return `\u0000CODE${idx}\u0000`;
    });

    // Bold & italic
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    out = out.replace(/~~([^~]+)~~/g, "<del>$1</del>");

    // Safe links (http/https only)
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

    // Restore inline code
    out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSlots[Number(idx)]);
    return out;
  }

  function renderMarkdownUncached(markdown) {
    if (!markdown) return "";

    const lines = markdown.replace(/\r\n/g, "\n").split("\n");
    const html = [];
    let i = 0;
    const len = lines.length;

    while (i < len) {
      const line = lines[i];

      // Fenced code block
      const fenceMatch = line.match(/^```([\w+-]*)\s*$/);
      if (fenceMatch) {
        const lang = fenceMatch[1] || "text";
        const codeLines = [];
        i++;
        while (i < len && !/^```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < len) i++; // consume closing fence
        const rawCode = codeLines.join("\n");
        const highlighted = highlightCode(rawCode, lang);
        html.push(
          `<div class="code-block"><div class="code-header"><span>${escapeHtml(lang)}</span><button type="button" class="copy-code-btn" data-copy-code="1">Copy</button></div><pre><code>${highlighted}</code></pre></div>`
        );
        continue;
      }

      // Blank line
      if (/^\s*$/.test(line)) {
        i++;
        continue;
      }

      // Horizontal rule
      if (/^(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
        html.push("<hr />");
        i++;
        continue;
      }

      // Heading
      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        html.push(`<h${level}>${renderInline(headingMatch[2])}</h${level}>`);
        i++;
        continue;
      }

      // Markdown Table
      if (
        line.includes("|") &&
        i + 1 < len &&
        /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
      ) {
        const parseRow = (r) =>
          r
            .trim()
            .replace(/^\|/, "")
            .replace(/\|$/, "")
            .split("|")
            .map((c) => renderInline(c.trim()));

        const headers = parseRow(line);
        i += 2; // skip header + separator
        const rows = [];
        while (i < len && lines[i].includes("|") && !/^\s*$/.test(lines[i])) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>`;
        const tbody = `<tbody>${rows
          .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
          .join("")}</tbody>`;
        html.push(`<div class="table-wrap"><table>${thead}${tbody}</table></div>`);
        continue;
      }

      // Blockquote
      if (line.startsWith(">")) {
        const qLines = [];
        while (i < len && lines[i].startsWith(">")) {
          qLines.push(lines[i].replace(/^>\s?/, ""));
          i++;
        }
        html.push(`<blockquote>${qLines.map(renderInline).join("<br/>")}</blockquote>`);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < len && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
          i++;
        }
        html.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < len && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
          i++;
        }
        html.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      // Paragraph (accumulate consecutive plain lines)
      const pLines = [];
      while (
        i < len &&
        !/^\s*$/.test(lines[i]) &&
        !/^```/.test(lines[i]) &&
        !/^#{1,4}\s+/.test(lines[i]) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !lines[i].startsWith(">") &&
        !/^(?:---+|\*\*\*+|___+)\s*$/.test(lines[i])
      ) {
        pLines.push(renderInline(lines[i]));
        i++;
      }
      html.push(`<p>${pLines.join("<br/>")}</p>`);
    }

    return html.join("");
  }

  function renderMarkdown(markdown, cacheKey) {
    if (!cacheKey) {
      return renderMarkdownUncached(markdown);
    }
    if (htmlCache.has(cacheKey)) {
      const cached = htmlCache.get(cacheKey);
      // LRU refresh
      htmlCache.delete(cacheKey);
      htmlCache.set(cacheKey, cached);
      return cached;
    }
    const rendered = renderMarkdownUncached(markdown);
    if (htmlCache.size >= CACHE_LIMIT) {
      const oldestKey = htmlCache.keys().next().value;
      htmlCache.delete(oldestKey);
    }
    htmlCache.set(cacheKey, rendered);
    return rendered;
  }

  function clearCache() {
    htmlCache.clear();
  }

  /**
   * Splits a single huge message into clean, fence-aware chunks so even a
   * 500,000-character message stays virtualized with only ~2-4KB mounted at once.
   */
  function splitIntoChunks(text, chunkSize) {
    const maxLen = Math.max(800, chunkSize || 2400);
    if (!text || text.length <= maxLen * 1.25) {
      return [text || ""];
    }

    const lines = text.split("\n");
    const chunks = [];
    let buf = [];
    let bufLen = 0;
    let inFence = false;
    let fenceLang = "";

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const fenceMatch = line.match(/^```([\w+-]*)\s*$/);
      const isCloseFence = inFence && /^```\s*$/.test(line);

      if (isCloseFence) {
        inFence = false;
        fenceLang = "";
      } else if (fenceMatch && !inFence) {
        inFence = true;
        fenceLang = fenceMatch[1] || "";
      }

      buf.push(line);
      bufLen += line.length + 1;

      const atNiceBoundary = !inFence && (line.trim() === "" || bufLen >= maxLen * 1.2);
      const forceBreakInsideHugeCode = inFence && bufLen >= maxLen * 1.4;

      if ((bufLen >= maxLen && atNiceBoundary) || forceBreakInsideHugeCode) {
        if (forceBreakInsideHugeCode) {
          buf.push("```");
          chunks.push(buf.join("\n"));
          buf = ["```" + fenceLang];
          bufLen = buf[0].length + 1;
        } else {
          chunks.push(buf.join("\n"));
          buf = [];
          bufLen = 0;
        }
      }
    }

    if (buf.length > 0) {
      if (inFence) buf.push("```");
      chunks.push(buf.join("\n"));
    }

    return chunks;
  }

  /**
   * Fast O(1)-ish token estimator (~4 chars per token for English/code).
   * Avoids regex/splitting on huge strings so pasting 500k chars is instant (<0.1ms).
   */
  function estimateTokensFast(text) {
    if (!text) return 0;
    return Math.ceil(text.length / 3.85);
  }

  AIStudio.Markdown = {
    render: renderMarkdown,
    clearCache,
    splitIntoChunks,
    estimateTokensFast,
    escapeHtml,
  };
})(window);
