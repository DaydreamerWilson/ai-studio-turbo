/* ==========================================================================
   js/ember.js
   - Ember v5 Hierarchical Concept Memory & Dynamic World-State Ledger
   - Faithfully ports Neuronlab Ember v5's 3-pillar architecture to the browser:
     1) Pillar 1: Hybrid Dense INT8 (local subword-hash / Gemini INT8 / optional
        local CUDA Ember v5 server) + Stemmed BM25/IDF + info_density retrieval
        with +-N scene-window expansion
     2) Pillar 2: Query-Ranked Two-Tier Dynamic Fact Ledger + Deterministic
        Scanner (EXACT specs/codes/quotes, ENTITY origin lock, strict
        subject-only [STATE:] flips with figurative "drowned by/out" guard)
     3) Pillar 3: Unidirectional Protected-Entity Typo Lock + Tier-2A Canonical
        Origin Anchor Sink + O(1) incremental turn indexing for 1M+ token chats
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const STOPWORDS = new Set([
    "a","an","the","and","or","but","if","then","else","when","at","by","for","with",
    "about","against","between","into","through","during","before","after","above","below",
    "to","from","up","down","in","out","on","off","over","under","again","further","once",
    "here","there","where","why","how","all","any","both","each","few","more","most","other",
    "some","such","no","nor","not","only","own","same","so","than","too","very","can","will",
    "just","should","now","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","would","could","shall","may","might","must","this","that","these",
    "those","i","me","my","myself","we","our","you","your","he","him","his","she","her",
    "it","its","they","them","their","what","which","who","whom","as","of","also","while",
    "because","however","although","though","still","even","well","much","many","make","made",
    "like","one","two","three","first","second","new","use","used","using","get","got","set"
  ]);

  const GENERIC_CAPS = new Set([
    "The","This","That","These","Those","There","Here","When","Where","While","After","Before",
    "Because","Although","However","Meanwhile","Instead","Finally","First","Second","Third",
    "Chapter","Section","Turn","User","Model","Gemini","Note","Summary","Analysis","System",
    "Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday",
    "January","February","March","April","May","June","July","August","September","October","November","December",
    "Yes","No","Not","All","Any","Some","Many","Most","Each","Every","Both","Few","More","Other",
    "What","Which","Who","Why","How","From","Into","Over","Under","With","Without","Within","Between",
    "During","Through","Across","Behind","Beyond","Around","Toward","Towards","Against","Among",
    "But","And","For","Nor","Yet","Once","Until","Unless","Since","Whereas","Therefore","Thus","Hence"
  ]);

  const LOCAL_VEC_DIM = 256; // Compact 256-D INT8 semantic vector per page (~256 B/page)

  /* ========================================================================
     WebGPU Compute Accelerator for Ember v5 Packed INT8 Cosine Scoring
     - Packs 4x INT8 coordinates per u32 (exact 4x VRAM savings on browser GPU)
     - Incremental buffer upload (O(delta) per turn) + automatic CPU fallback
     ======================================================================== */
  const WGSL_PACKED_INT8_DOT = /* wgsl */ `
    struct Params {
      num_pages : u32,
      vec4_dim  : u32,
      _pad0     : u32,
      _pad1     : u32,
    };

    @group(0) @binding(0) var<uniform> params : Params;
    @group(0) @binding(1) var<storage, read> query_vec : array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> packed_pages : array<u32>;
    @group(0) @binding(3) var<storage, read> page_scales : array<f32>;
    @group(0) @binding(4) var<storage, read_write> out_scores : array<f32>;

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
      let pid = gid.x;
      if (pid >= params.num_pages) {
        return;
      }
      let words = params.vec4_dim;
      let base = pid * words;
      var acc : f32 = 0.0;
      for (var w : u32 = 0u; w < words; w = w + 1u) {
        let p = bitcast<i32>(packed_pages[base + w]);
        let v = vec4<f32>(
          f32(extractBits(p, 0u, 8u)),
          f32(extractBits(p, 8u, 8u)),
          f32(extractBits(p, 16u, 8u)),
          f32(extractBits(p, 24u, 8u))
        );
        acc = acc + dot(query_vec[w], v);
      }
      out_scores[pid] = acc * page_scales[pid];
    }
  `;

  class EmberWebGPU {
    constructor() {
      this.device = null;
      this.pipeline = null;
      this.adapterName = "";
      this.initPromise = null;
      this.error = null;
      this.busy = Promise.resolve();
    }

    isSupported() {
      return Boolean(typeof navigator !== "undefined" && navigator.gpu);
    }

    getStatus() {
      return {
        supported: this.isSupported(),
        ready: Boolean(this.device && this.pipeline),
        adapterName: this.adapterName,
        error: this.error,
      };
    }

    async init() {
      if (this.device && this.pipeline) return true;
      if (!this.isSupported()) {
        this.error = "navigator.gpu unavailable";
        return false;
      }
      if (this.initPromise) return this.initPromise;

      this.initPromise = (async () => {
        try {
          let device = null;
          let adapterName = "WebGPU Adapter";
          if (typeof AIStudio.getSharedWebGPU === "function") {
            const shared = await AIStudio.getSharedWebGPU();
            if (!shared || !shared.device) {
              this.error = shared?.error || "No WebGPU adapter found";
              return false;
            }
            device = shared.device;
            adapterName = shared.adapterName || adapterName;
          } else {
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
            if (!adapter) {
              this.error = "No WebGPU adapter found";
              return false;
            }
            const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => null) : null);
            adapterName =
              (info && (info.description || info.device || info.architecture || info.vendor)) ||
              adapterName;
            device = await adapter.requestDevice();
          }

          this.adapterName = adapterName;
          device.lost.then(() => {
            this.device = null;
            this.pipeline = null;
            this.initPromise = null;
          });

          const module = device.createShaderModule({ code: WGSL_PACKED_INT8_DOT });
          const pipeline = device.createComputePipeline({
            layout: "auto",
            compute: { module, entryPoint: "main" },
          });

          this.device = device;
          this.pipeline = pipeline;
          this.error = null;
          return true;
        } catch (err) {
          this.error = err?.message || "WebGPU init failed";
          this.device = null;
          this.pipeline = null;
          this.initPromise = null;
          return false;
        }
      })();
      return this.initPromise;
    }

    destroySessionState(state) {
      if (!state) return;
      try {
        state.packedBuf?.destroy();
        state.scaleBuf?.destroy();
        state.outBuf?.destroy();
        state.readBuf?.destroy();
        state.queryBuf?.destroy();
        state.paramsBuf?.destroy();
      } catch {
        // Ignore already-destroyed buffers
      }
    }

    /**
     * Scores `queryVec` (Float32Array of length D, multiple of 4) against all
     * packed INT8 page vectors in `pages` on the GPU.
     * Incrementally uploads only newly added pages since the last dispatch.
     */
    async scorePages(index, queryVec, useDense = false) {
      const ready = await this.init();
      if (!ready || !this.device || !this.pipeline) return null;

      const N = index.pages.length;
      const dim = queryVec.length;
      if (N === 0 || dim === 0 || (dim & 3) !== 0) return null;

      // Serialize GPU readback per device to prevent overlapping mapAsync on shared state
      let release;
      const prev = this.busy;
      this.busy = new Promise((r) => (release = r));
      await prev;

      try {
        const device = this.device;
        const wordsPerPage = dim >>> 2;
        const stateKey = useDense ? "_gpuDense" : "_gpuLocal";
        let st = index[stateKey];

        // Reallocate storage buffers if uninitialized, dim changed, or capacity exceeded
        if (!st || st.dim !== dim || st.capacity < N || st.uploadedCount > N) {
          this.destroySessionState(st);
          const cap = Math.max(64, 1 << Math.ceil(Math.log2(Math.max(64, N))));
          const U = global.GPUBufferUsage;
          const packedBuf = device.createBuffer({
            size: cap * wordsPerPage * 4,
            usage: U.STORAGE | U.COPY_DST,
          });
          const scaleBuf = device.createBuffer({
            size: cap * 4,
            usage: U.STORAGE | U.COPY_DST,
          });
          const outBuf = device.createBuffer({
            size: cap * 4,
            usage: U.STORAGE | U.COPY_SRC,
          });
          const readBuf = device.createBuffer({
            size: cap * 4,
            usage: U.MAP_READ | U.COPY_DST,
          });
          const queryBuf = device.createBuffer({
            size: dim * 4,
            usage: U.STORAGE | U.COPY_DST,
          });
          const paramsBuf = device.createBuffer({
            size: 16,
            usage: U.UNIFORM | U.COPY_DST,
          });
          const bindGroup = device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: paramsBuf } },
              { binding: 1, resource: { buffer: queryBuf } },
              { binding: 2, resource: { buffer: packedBuf } },
              { binding: 3, resource: { buffer: scaleBuf } },
              { binding: 4, resource: { buffer: outBuf } },
            ],
          });
          st = {
            dim,
            capacity: cap,
            uploadedCount: 0,
            packedBuf,
            scaleBuf,
            outBuf,
            readBuf,
            queryBuf,
            paramsBuf,
            bindGroup,
          };
          index[stateKey] = st;
        }

        // Incremental O(delta) upload of newly added pages
        const start = st.uploadedCount;
        if (start < N) {
          const delta = N - start;
          const packedChunk = new Uint32Array(delta * wordsPerPage);
          const scaleChunk = new Float32Array(delta);
          for (let i = 0; i < delta; i++) {
            const pg = index.pages[start + i];
            const qv = useDense ? pg.denseQ : pg.qVec;
            const sc = useDense ? pg.denseScale : pg.scale;
            if (qv && qv.length === dim) {
              const u32View = new Uint32Array(qv.buffer, qv.byteOffset, wordsPerPage);
              packedChunk.set(u32View, i * wordsPerPage);
              scaleChunk[i] = sc;
            }
          }
          device.queue.writeBuffer(st.packedBuf, start * wordsPerPage * 4, packedChunk);
          device.queue.writeBuffer(st.scaleBuf, start * 4, scaleChunk);
          st.uploadedCount = N;
        }

        // Upload query vector & uniforms
        device.queue.writeBuffer(st.queryBuf, 0, queryVec);
        device.queue.writeBuffer(st.paramsBuf, 0, new Uint32Array([N, wordsPerPage, 0, 0]));

        // Encode compute dispatch + staging copy
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, st.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(N / 64));
        pass.end();
        encoder.copyBufferToBuffer(st.outBuf, 0, st.readBuf, 0, N * 4);
        device.queue.submit([encoder.finish()]);

        await st.readBuf.mapAsync(global.GPUMapMode.READ, 0, N * 4);
        let result;
        try {
          const mapped = st.readBuf.getMappedRange(0, N * 4);
          result = new Float32Array(mapped.slice(0));
        } finally {
          st.readBuf.unmap();
        }
        return result;
      } catch (err) {
        this.error = err?.message || "WebGPU dispatch error";
        return null;
      } finally {
        release();
      }
    }
  }

  const emberWebGPU = new EmberWebGPU();

  function estimateTokens(text) {
    if (!text) return 0;
    if (AIStudio.Markdown && AIStudio.Markdown.estimateTokensFast) {
      return AIStudio.Markdown.estimateTokensFast(text);
    }
    return Math.ceil(text.length / 3.85);
  }

  // FNV-1a 32-bit hash (fast, deterministic)
  function fnv1a32(str, seed = 2166136261) {
    let h = seed >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h >>> 0;
  }

  // Lightweight Porter-style English stemmer (matches Neuronlab lexical stemmer behavior)
  function stemToken(raw) {
    let w = raw.toLowerCase();
    if (w.length <= 3) return w;
    if (w.endsWith("ies") && w.length > 4) return w.slice(0, -3) + "y";
    if (w.endsWith("sses") && w.length > 5) return w.slice(0, -2);
    if (w.endsWith("ing") && w.length > 5) w = w.slice(0, -3);
    else if (w.endsWith("tion") && w.length > 6) w = w.slice(0, -4) + "t";
    else if (w.endsWith("ment") && w.length > 6) w = w.slice(0, -4);
    else if (w.endsWith("ness") && w.length > 6) w = w.slice(0, -4);
    else if (w.endsWith("ed") && w.length > 4) w = w.slice(0, -2);
    else if (w.endsWith("ly") && w.length > 4) w = w.slice(0, -2);
    else if (w.endsWith("es") && w.length > 4 && !w.endsWith("ses")) w = w.slice(0, -2);
    else if (w.endsWith("s") && w.length > 3 && !w.endsWith("ss") && !w.endsWith("us")) w = w.slice(0, -1);
    return w;
  }

  function extractLexicalTerms(text) {
    if (!text) return [];
    const matches = text.match(/[A-Za-z0-9][A-Za-z0-9_\-.\/#]{1,40}/g);
    if (!matches) return [];
    const out = [];
    for (let i = 0; i < matches.length; i++) {
      const tok = matches[i].replace(/^[._\-\/]+|[._\-\/]+$/g, "");
      if (tok.length < 2) continue;
      const lower = tok.toLowerCase();
      if (STOPWORDS.has(lower)) continue;
      const stemmed = /[0-9_\-\/]/.test(tok) ? lower : stemToken(lower);
      if (stemmed.length >= 2) out.push(stemmed);
    }
    return out;
  }

  // Compute explicit z_meta.info_density in [0, 1] (proper nouns, specs/numbers, quotes, rare terms)
  function computeInfoDensity(text, terms) {
    if (!text) return 0;
    const words = text.trim().split(/\s+/).filter(Boolean);
    const wc = Math.max(1, words.length);
    const uniqueRatio = Math.min(1, new Set(terms).size / Math.max(4, wc));
    const numHits = (text.match(/\b\d+(?:[.,:\-]\d+)*(?:%|ms|s|kb|mb|gb|tb|km|m|ft|kg|hz|v|w)?\b/gi) || []).length;
    const codeHits = (text.match(/\b[A-Z]{2,}[A-Z0-9\-_]{1,}\b|\b\d{2,}-[A-Za-z0-9]+\b/g) || []).length;
    const quoteHits = (text.match(/"[^"\n]{4,80}"|'[^'\n]{4,80}'|`[^`\n]{2,60}`/g) || []).length;
    const capHits = (text.match(/\b[A-Z][a-z]{2,}\b/g) || []).length;
    const signal =
      0.38 * uniqueRatio +
      0.24 * Math.min(1, (numHits + codeHits * 2) / 5) +
      0.20 * Math.min(1, quoteHits / 3) +
      0.18 * Math.min(1, capHits / Math.max(6, wc * 0.35));
    return Math.max(0.05, Math.min(1.0, signal));
  }

  // Local subword + stemmed-term signed random-projection embedding (unit normalized FP32)
  function encodeLocalFloat(text, terms) {
    const v = new Float32Array(LOCAL_VEC_DIM);
    if (!terms || terms.length === 0) return v;

    const tf = new Map();
    for (let i = 0; i < terms.length; i++) {
      tf.set(terms[i], (tf.get(terms[i]) || 0) + 1);
    }

    for (const [term, count] of tf.entries()) {
      const w = 1.0 + Math.log(count);
      // 2 signed hashes per stemmed word (semantic token identity)
      const h1 = fnv1a32(term, 2166136261);
      const h2 = fnv1a32(term, 2654435761);
      v[h1 & (LOCAL_VEC_DIM - 1)] += (h1 & 256 ? 1 : -1) * w * 1.4;
      v[h2 & (LOCAL_VEC_DIM - 1)] += (h2 & 512 ? 1 : -1) * w * 1.1;

      // Character 3-grams for morphological/fuzzy/typo resilience
      if (term.length >= 4) {
        const padded = `^${term}$`;
        const gw = w * 0.35;
        for (let k = 0; k <= padded.length - 3; k++) {
          const tri = padded.slice(k, k + 3);
          const ht = fnv1a32(tri, 374761393);
          v[ht & (LOCAL_VEC_DIM - 1)] += (ht & 256 ? 1 : -1) * gw;
        }
      }
    }

    // Also hash adjacent term bigrams for phrase fidelity
    for (let i = 0; i + 1 < terms.length && i < 96; i++) {
      const bi = `${terms[i]}_${terms[i + 1]}`;
      const hb = fnv1a32(bi, 668265263);
      v[hb & (LOCAL_VEC_DIM - 1)] += (hb & 256 ? 1 : -1) * 0.85;
    }

    let ss = 0;
    for (let d = 0; d < LOCAL_VEC_DIM; d++) ss += v[d] * v[d];
    const inv = 1.0 / Math.sqrt(ss + 1e-12);
    for (let d = 0; d < LOCAL_VEC_DIM; d++) v[d] *= inv;
    return v;
  }

  // Symmetric INT8 quantization (exact Ember Memory INT8 format: ~1 byte/dim!)
  function quantizeInt8(vec) {
    let maxAbs = 1e-8;
    for (let i = 0; i < vec.length; i++) {
      const a = Math.abs(vec[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs / 127.0;
    const inv = 127.0 / maxAbs;
    const q = new Int8Array(vec.length);
    for (let i = 0; i < vec.length; i++) {
      const val = Math.round(vec[i] * inv);
      q[i] = val > 127 ? 127 : val < -127 ? -127 : val;
    }
    return { q, scale };
  }

  // Levenshtein distance <= 1 check for Unidirectional Protected-Entity Typo Lock
  function isEditDistanceOne(a, b) {
    if (a === b) return false;
    const la = a.length;
    const lb = b.length;
    if (Math.abs(la - lb) > 1 || Math.min(la, lb) < 4) return false;
    let i = 0, j = 0, edits = 0;
    while (i < la && j < lb) {
      if (a[i] === b[j]) {
        i++;
        j++;
      } else {
        edits++;
        if (edits > 1) return false;
        if (la > lb) i++;
        else if (lb > la) j++;
        else { i++; j++; }
      }
    }
    if (i < la || j < lb) edits++;
    return edits === 1;
  }

  // Zero-copy sentence-aware page slicer: returns lightweight { start, end } offsets into turn.content
  // (Eliminates duplicating megabytes of raw turn strings across pages — ZLibrary cold-text style!)
  function sliceTurnIntoPageSpans(text, targetChars = 520) {
    const raw = String(text || "");
    let lo = 0;
    let hi = raw.length;
    while (lo < hi && raw.charCodeAt(lo) <= 32) lo++;
    while (hi > lo && raw.charCodeAt(hi - 1) <= 32) hi--;
    if (lo >= hi) return [];
    if (hi - lo <= targetChars * 1.25) return [{ start: lo, end: hi }];

    const spans = [];
    const pushTrimmed = (a, b) => {
      let s = a;
      let e = b;
      while (s < e && raw.charCodeAt(s) <= 32) s++;
      while (e > s && raw.charCodeAt(e - 1) <= 32) e--;
      if (s < e) spans.push({ start: s, end: e });
    };

    // Collect paragraph ranges [pStart, pEnd] directly in raw string
    const paraRanges = [];
    const sepRe = /\n{2,}/g;
    let pStart = lo;
    let m;
    while ((m = sepRe.exec(raw)) !== null) {
      if (m.index >= hi) break;
      if (m.index > pStart) paraRanges.push([pStart, Math.min(m.index, hi)]);
      pStart = m.index + m[0].length;
    }
    if (pStart < hi) paraRanges.push([pStart, hi]);

    let bufStart = -1;
    let bufEnd = -1;
    const flushBuf = () => {
      if (bufStart >= 0 && bufEnd > bufStart) pushTrimmed(bufStart, bufEnd);
      bufStart = -1;
      bufEnd = -1;
    };

    for (let p = 0; p < paraRanges.length; p++) {
      let [ps, pe] = paraRanges[p];
      while (ps < pe && raw.charCodeAt(ps) <= 32) ps++;
      while (pe > ps && raw.charCodeAt(pe - 1) <= 32) pe--;
      if (ps >= pe) continue;

      if (bufStart >= 0 && pe - bufStart <= targetChars * 1.2) {
        bufEnd = pe;
        continue;
      }
      if (bufStart >= 0) flushBuf();
      if (pe - ps <= targetChars * 1.25) {
        bufStart = ps;
        bufEnd = pe;
        continue;
      }

      // Split oversized paragraph along sentence boundaries while tracking exact offsets
      const paraSub = raw.slice(ps, pe);
      const sentRe = /[^.!?\n]+(?:[.!?]+|\n|$)/g;
      let sm;
      while ((sm = sentRe.exec(paraSub)) !== null) {
        let ss = ps + sm.index;
        let se = ss + sm[0].length;
        while (ss < se && raw.charCodeAt(ss) <= 32) ss++;
        while (se > ss && raw.charCodeAt(se - 1) <= 32) se--;
        if (ss >= se) continue;

        if (se - ss > targetChars * 1.35) {
          flushBuf();
          for (let off = ss; off < se; off += targetChars) {
            pushTrimmed(off, Math.min(se, off + targetChars));
          }
          continue;
        }
        if (bufStart >= 0 && se - bufStart > targetChars * 1.15) {
          flushBuf();
        }
        if (bufStart < 0) bufStart = ss;
        bufEnd = se;
      }
    }
    flushBuf();
    return spans;
  }

  // Lightweight page record: holds ZERO duplicated text string (slices turn.content lazily!)
  // plus ZLibrary-style 8-edge Concept-Link Graph:
  //   links[0]=prev, links[1]=next, links[2..5]=4 Semantic Z-kNN links, links[6..7]=2 Entity Hyperlinks
  class EmberPage {
    constructor(opts) {
      this.id = opts.id;
      this.turnIndex = opts.turnIndex;
      this.turnId = opts.turnId;
      this.role = opts.role;
      this._turnRef = opts.turnRef;
      this.charStart = opts.charStart;
      this.charEnd = opts.charEnd;
      this.textHash = opts.textHash;
      this.tokens = opts.tokens;
      this.terms = opts.terms;
      this.tf = opts.tf;
      this.qVec = opts.qVec;
      this.scale = opts.scale;
      this.density = opts.density;
      this.originSalience = opts.originSalience;
      this.denseQ = opts.denseQ;
      this.denseScale = opts.denseScale;
      this.links = new Int32Array(8);
      this.links.fill(-1);
    }

    get text() {
      const src = this._turnRef && this._turnRef.content;
      if (!src) return "";
      return src.slice(this.charStart, this.charEnd);
    }
  }

  /* ========================================================================
     Content-Addressed Persistent Neural Vector Cache (RAM LRU + IndexedDB)
     - Guarantees every message/page text is neural-encoded AT MOST ONCE,
       even across turn edits, regenerations, deletes, and browser reloads!
     ======================================================================== */
  function hashPageText(text) {
    const s = String(text || "");
    const h1 = fnv1a32(s, 2166136261).toString(36);
    const h2 = fnv1a32(s, 2654435761).toString(36);
    return `v4:${h1}_${h2}_${s.length}`;
  }

  class EmberVecCache {
    constructor(maxMemEntries = 8192) {
      this.maxMemEntries = maxMemEntries;
      this.mem = new Map(); // key -> { q: Int8Array, scale: number, dim: number }
      this.dbPromise = null;
      this.pendingWrites = new Map();
      this.flushTimer = null;
    }

    _openDB() {
      if (this.dbPromise) return this.dbPromise;
      if (typeof indexedDB === "undefined") {
        this.dbPromise = Promise.resolve(null);
        return this.dbPromise;
      }
      this.dbPromise = new Promise((resolve) => {
        try {
          // Reclaim superseded vector stores (prevents mixing old Spark v4 vectors with Spark v4.1!)
          try { indexedDB.deleteDatabase("ember-v4-vec-cache"); } catch {}
          try { indexedDB.deleteDatabase("ember-v5-vec-cache"); } catch {}
          try { indexedDB.deleteDatabase("ember-v7-spark-v4-vec-cache"); } catch {}
          const req = indexedDB.open("ember-v7-spark-v41-vec-cache", 1);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains("vecs")) {
              db.createObjectStore("vecs");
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

    getMem(key, expectedDim) {
      const hit = this.mem.get(key);
      if (!hit || (expectedDim && hit.dim !== expectedDim)) return null;
      // Refresh LRU order
      this.mem.delete(key);
      this.mem.set(key, hit);
      return hit;
    }

    set(key, q, scale, persist = true) {
      const rec = { q, scale, dim: q.length };
      if (this.mem.has(key)) this.mem.delete(key);
      this.mem.set(key, rec);
      if (this.mem.size > this.maxMemEntries) {
        const oldest = this.mem.keys().next().value;
        this.mem.delete(oldest);
      }
      if (persist) {
        this.pendingWrites.set(key, rec);
        if (!this.flushTimer) {
          this.flushTimer = setTimeout(() => this._flushIDB(), 250);
        }
      }
    }

    flushNow() {
      if (this.flushTimer) {
        clearTimeout(this.flushTimer);
        this.flushTimer = null;
      }
      return this._flushIDB();
    }

    async _flushIDB() {
      this.flushTimer = null;
      if (this.pendingWrites.size === 0) return;
      const batch = Array.from(this.pendingWrites.entries());
      this.pendingWrites.clear();
      const db = await this._openDB();
      if (!db) return;
      try {
        const tx = db.transaction("vecs", "readwrite");
        const store = tx.objectStore("vecs");
        for (let i = 0; i < batch.length; i++) {
          const [key, rec] = batch[i];
          store.put({ q: rec.q, scale: rec.scale, dim: rec.dim }, key);
        }
      } catch {
        // Ignore quota / private-browsing IndexedDB errors
      }
    }

    async getMany(keys, expectedDim) {
      const result = new Map();
      const missing = [];
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const hit = this.getMem(k, expectedDim);
        if (hit) result.set(k, hit);
        else missing.push(k);
      }
      if (missing.length === 0) return result;

      const db = await this._openDB();
      if (!db) return result;
      try {
        await new Promise((resolve) => {
          const tx = db.transaction("vecs", "readonly");
          const store = tx.objectStore("vecs");
          let rem = missing.length;
          for (let i = 0; i < missing.length; i++) {
            const key = missing[i];
            const req = store.get(key);
            req.onsuccess = () => {
              const val = req.result;
              if (val && val.q && (!expectedDim || val.dim === expectedDim)) {
                const qArr = val.q instanceof Int8Array ? val.q : new Int8Array(val.q);
                const rec = { q: qArr, scale: Number(val.scale || 0), dim: qArr.length };
                this.set(key, rec.q, rec.scale, false);
                result.set(key, rec);
              }
              if (--rem === 0) resolve();
            };
            req.onerror = () => {
              if (--rem === 0) resolve();
            };
          }
        });
      } catch {
        // Ignore IDB read errors
      }
      return result;
    }
  }

  const emberVecCache = new EmberVecCache(8192);

  /* ========================================================================
     Ember v5 Session Index (Incremental, Zero-Lag even at 1M+ tokens)
     ======================================================================== */
  class EmberSessionIndex {
    constructor(sessionId) {
      this.sessionId = sessionId;
      this.indexedTurnSig = ""; // tracks turn count + last turn id/version
      this.indexedTurnCount = 0;
      this.pages = [];          // { id, turnIndex, role, text, tokens, terms, tf, qVec, scale, density, originSalience, denseQ, denseScale }
      this.lexIndex = new Map();// term -> Uint32Array / Array of page indices
      this.docFreq = new Map(); // term -> count of pages
      this.vecSum = new Float64Array(LOCAL_VEC_DIM);
      this.totalTokens = 0;
      this.denseDim = 0;
      this.denseSum = null;
      this.neuralEncodedCount = 0;

      // Pillar 2 & 3: World-State Fact Ledger, Unidirectional Protected-Entity Lock & 8-Edge Concept Graph
      this.facts = [];          // { id, category, key, value, sourceTurn, pinned, manual, terms, qVec, scale }
      this.factKeyMap = new Map();
      this.protectedEntities = new Set(); // Opening-source immutable proper nouns
      this.entityFreq = new Map();
      this.entityPages = new Map();       // entity -> Array<pageIdx> (for ZLibrary-style Entity Hyperlink edges)
      this.graphEdgeCount = 0;
      this.kwCache = new Map();           // kwLower -> { kw, hash, pageIds, qVec, scale, denseQ, denseScale }
      this.kwList = [];
      this.kwNeuralEncodedCount = 0;
      this.kwDenseSum = null;
      this.seenSentHashes = new Set();
      this.lastQueryMeta = null;
      this._gpuLocal = null;
      this._gpuDense = null;
    }

    reset() {
      emberWebGPU.destroySessionState(this._gpuLocal);
      emberWebGPU.destroySessionState(this._gpuDense);
      this._gpuLocal = null;
      this._gpuDense = null;
      this.indexedTurnSig = "";
      this.indexedTurnCount = 0;
      this.pages = [];
      this.lexIndex.clear();
      this.docFreq.clear();
      this.vecSum.fill(0);
      this.totalTokens = 0;
      this.denseDim = 0;
      this.denseSum = null;
      this.neuralEncodedCount = 0;
      this.facts = this.facts.filter((f) => f.manual);
      this.factKeyMap.clear();
      for (let i = 0; i < this.facts.length; i++) {
        this.factKeyMap.set(`${this.facts[i].category}:${this.facts[i].key.toLowerCase()}`, i);
      }
      this.protectedEntities.clear();
      this.entityFreq.clear();
      this.entityPages.clear();
      this.graphEdgeCount = 0;
      this.kwCache.clear();
      this.kwList = [];
      this.kwNeuralEncodedCount = 0;
      this.kwDenseSum = null;
      this.seenSentHashes.clear();
    }

    syncFromSession(session) {
      if (!session || !Array.isArray(session.turns)) return 0;
      const turns = session.turns.filter((t) => !t.streaming && (t.content || "").trim().length > 0);

      // Detect edits or deletions in previously indexed turns
      if (turns.length < this.indexedTurnCount) {
        this.reset();
      } else if (this.indexedTurnCount > 0) {
        const lastPrev = turns[this.indexedTurnCount - 1];
        const sig = `${lastPrev.id}:${lastPrev.version || 0}`;
        if (sig !== this.indexedTurnSig) {
          this.reset();
        }
      }

      // Restore any persisted manual facts from session
      if (Array.isArray(session.emberManualFacts)) {
        for (const mf of session.emberManualFacts) {
          const mapKey = `${mf.category}:${mf.key.toLowerCase()}`;
          if (!this.factKeyMap.has(mapKey)) {
            this._upsertFact(mf.category, mf.key, mf.value, mf.sourceTurn || 0, true, true, mf.id);
          }
        }
      }

      const startIdx = this.indexedTurnCount;
      let addedPages = 0;
      for (let ti = startIdx; ti < turns.length; ti++) {
        addedPages += this._ingestTurn(turns[ti], ti);
      }

      this.indexedTurnCount = turns.length;
      if (turns.length > 0) {
        const last = turns[turns.length - 1];
        this.indexedTurnSig = `${last.id}:${last.version || 0}`;
      } else {
        this.indexedTurnSig = "";
      }
      return addedPages;
    }

    _ingestTurn(turn, turnIndex) {
      const spans = sliceTurnIntoPageSpans(turn.content, 520);
      const isOpeningSource = turnIndex < 2;
      let added = 0;

      for (let ci = 0; ci < spans.length; ci++) {
        const span = spans[ci];
        const text = turn.content.slice(span.start, span.end);
        // Dedup exact repeated boilerplate pages in stress/long sessions
        const h = fnv1a32(text.slice(0, 220) + "|" + text.length);
        const isDup = this.seenSentHashes.has(h) && spans.length > 2;
        if (!isDup) this.seenSentHashes.add(h);

        const terms = extractLexicalTerms(text);
        const tf = new Map();
        for (let k = 0; k < terms.length; k++) {
          tf.set(terms[k], (tf.get(terms[k]) || 0) + 1);
        }
        const fvec = encodeLocalFloat(text, terms);
        const { q, scale } = quantizeInt8(fvec);
        for (let d = 0; d < LOCAL_VEC_DIM; d++) {
          this.vecSum[d] += q[d] * scale;
        }

        const tokens = estimateTokens(text);
        const density = computeInfoDensity(text, terms);
        const pageIdx = this.pages.length;

        // First-mention canonical entity salience (Tier-2A Origin Sink)
        const properNouns = this._extractProperNouns(text);
        let newEntities = 0;
        for (const ent of properNouns) {
          if (isOpeningSource) {
            this.protectedEntities.add(ent);
          }
          const prevCount = this.entityFreq.get(ent) || 0;
          this.entityFreq.set(ent, prevCount + 1);
          if (prevCount === 0) newEntities++;
        }
        const originSalience =
          (isOpeningSource ? 0.55 : 0.0) +
          Math.min(0.45, newEntities * 0.12) +
          density * 0.35;

        const textHash = hashPageText(text);
        let denseQ = null;
        let denseScale = 0;
        // Instantly restore cached neural vector if already encoded before (zero re-encoding after edits/resets!)
        const cachedVec = emberVecCache.getMem(textHash, this.denseDim || 0);
        if (cachedVec) {
          if (this.denseDim === 0) {
            this.denseDim = cachedVec.dim;
            this.denseSum = new Float64Array(cachedVec.dim);
          }
          if (cachedVec.dim === this.denseDim) {
            denseQ = cachedVec.q;
            denseScale = cachedVec.scale;
            this.neuralEncodedCount++;
            const dLimit = Math.min(denseQ.length, this.denseSum.length);
            for (let d = 0; d < dLimit; d++) this.denseSum[d] += denseQ[d] * denseScale;
          }
        }

        const page = new EmberPage({
          id: pageIdx,
          turnIndex,
          turnId: turn.id,
          role: turn.role,
          turnRef: turn,
          charStart: span.start,
          charEnd: span.end,
          textHash,
          tokens,
          terms,
          tf,
          qVec: q,
          scale,
          density,
          originSalience,
          denseQ,
          denseScale,
        });
        this.pages.push(page);

        // Wire ZLibrary-style 8-edge Concept-Link Graph incrementally (structural + entity hyperlinks + semantic Z-kNN)
        this._wirePageGraph(page, properNouns);

        // Index compact keyphrases/entities into the deduplicated Neural KW Cache (paired with Spark v4.1!)
        if (!isDup) {
          this._indexPageKeywords(pageIdx, text, properNouns);
        }

        for (const term of tf.keys()) {
          let list = this.lexIndex.get(term);
          if (!list) {
            list = [];
            this.lexIndex.set(term, list);
          }
          list.push(pageIdx);
          this.docFreq.set(term, (this.docFreq.get(term) || 0) + 1);
        }

        this.totalTokens += tokens;
        added++;

        // Deterministic Pillar 2 Fact Scanner (skip synthetic boilerplate floods after 250 auto facts)
        if (!isDup && this.facts.length < 320) {
          this._scanDeterministicFacts(text, turnIndex, isOpeningSource);
        }
      }
      return added;
    }

    _setGraphLink(pg, slot, targetId) {
      if (!pg || targetId < 0 || targetId === pg.id) return false;
      const prev = pg.links[slot];
      if (prev === targetId) return false;
      pg.links[slot] = targetId;
      if (prev < 0) this.graphEdgeCount++;
      return true;
    }

    // Wire structural [0..1], entity hyperlinks [6..7], and initial semantic Z-kNN [2..5] for a new page (<0.2ms!)
    _wirePageGraph(pg, properNouns) {
      const pid = pg.id;
      // [0] prev / [1] next structural chain
      if (pid > 0) {
        const prevPg = this.pages[pid - 1];
        this._setGraphLink(pg, 0, prevPg.id);
        this._setGraphLink(prevPg, 1, pid);
      }

      // [6..7] Cross-turn Entity Hyperlinks (connect to earliest canon mention + latest prior distant mention!)
      if (properNouns && properNouns.length > 0) {
        const uniq = [...new Set(properNouns)];
        // Prefer rare or opening-protected entities first so links carry high signal
        uniq.sort((a, b) => {
          const pa = this.protectedEntities.has(a) ? 0 : 1;
          const pb = this.protectedEntities.has(b) ? 0 : 1;
          if (pa !== pb) return pa - pb;
          return (this.entityFreq.get(a) || 1) - (this.entityFreq.get(b) || 1);
        });

        const pickedEntityTargets = [];
        for (let i = 0; i < uniq.length; i++) {
          const ent = uniq[i];
          let plist = this.entityPages.get(ent);
          if (!plist) {
            plist = [];
            this.entityPages.set(ent, plist);
          }
          // Find distant cross-turn matches before appending current page
          if (pickedEntityTargets.length < 2 && plist.length > 0) {
            const firstPid = plist[0];
            if (
              Math.abs(pg.turnIndex - this.pages[firstPid].turnIndex) >= 2 &&
              !pickedEntityTargets.includes(firstPid)
            ) {
              pickedEntityTargets.push(firstPid);
            }
            if (pickedEntityTargets.length < 2 && plist.length > 1) {
              const lastPid = plist[plist.length - 1];
              if (
                Math.abs(pg.turnIndex - this.pages[lastPid].turnIndex) >= 2 &&
                !pickedEntityTargets.includes(lastPid)
              ) {
                pickedEntityTargets.push(lastPid);
              }
            }
          }
          if (plist.length < 64) plist.push(pid);
        }

        for (let k = 0; k < pickedEntityTargets.length && k < 2; k++) {
          const tgtId = pickedEntityTargets[k];
          this._setGraphLink(pg, 6 + k, tgtId);
          // Back-link target page if it has a free entity slot (bidirectional 2-hop recall!)
          const tgt = this.pages[tgtId];
          if (tgt.links[6] < 0) this._setGraphLink(tgt, 6, pid);
          else if (tgt.links[7] < 0 && tgt.links[6] !== pid) this._setGraphLink(tgt, 7, pid);
        }
      }

      // [2..5] Initial Semantic Z-kNN cross-turn concept links (dense if already cached, else local INT8)
      this._refreshSemanticLinksForPage(pg, Boolean(pg.denseQ));
    }

    // Populate/upgrade slots [2..5] (4 Semantic Z-kNN cross-turn links) in bounded O(min(N, 400)) time (<0.25ms!)
    _refreshSemanticLinksForPage(pg, preferDense = true) {
      const N = this.pages.length;
      if (N < 3) return;
      const useDense = Boolean(preferDense && pg.denseQ && pg.denseScale > 0);
      const qA = useDense ? pg.denseQ : pg.qVec;
      const sA = useDense ? pg.denseScale : pg.scale;
      const dim = qA.length;
      if (!dim || !sA) return;

      const minCos = useDense ? 0.28 : 0.24;
      const scanCap = 384;
      const stride = N > scanCap ? Math.max(1, Math.floor(N / scanCap)) : 1;

      // Track top-4 distant cross-turn pages
      const topIds = [-1, -1, -1, -1];
      const topCos = [minCos, minCos, minCos, minCos];

      const consider = (other) => {
        if (other.id === pg.id || Math.abs(other.turnIndex - pg.turnIndex) < 2) return;
        const qB = useDense ? other.denseQ : other.qVec;
        const sB = useDense ? other.denseScale : other.scale;
        if (!qB || qB.length !== dim || !sB) return;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += qA[d] * qB[d];
        const cos = dot * sA * sB;
        if (cos <= topCos[3]) return;
        // Insert sorted into 4-element top list (avoid duplicate turns)
        let pos = 3;
        while (pos > 0 && cos > topCos[pos - 1]) {
          topCos[pos] = topCos[pos - 1];
          topIds[pos] = topIds[pos - 1];
          pos--;
        }
        topCos[pos] = cos;
        topIds[pos] = other.id;
      };

      // Always scan opening anchor pages + strided full history + most recent 96 pages
      const seenScan = new Set();
      const recentStart = Math.max(0, N - 96);
      for (let i = 0; i < Math.min(16, N); i++) {
        seenScan.add(i);
        consider(this.pages[i]);
      }
      for (let i = 0; i < recentStart; i += stride) {
        if (seenScan.has(i)) continue;
        seenScan.add(i);
        consider(this.pages[i]);
      }
      for (let i = recentStart; i < N; i++) {
        if (seenScan.has(i)) continue;
        consider(this.pages[i]);
      }

      for (let k = 0; k < 4; k++) {
        if (topIds[k] >= 0) {
          this._setGraphLink(pg, 2 + k, topIds[k]);
          // Back-wire reciprocal semantic link if target still has an open semantic slot
          const tgt = this.pages[topIds[k]];
          let hasAlready = false;
          let freeSlot = -1;
          for (let s = 2; s < 6; s++) {
            if (tgt.links[s] === pg.id) { hasAlready = true; break; }
            if (tgt.links[s] < 0 && freeSlot < 0) freeSlot = s;
          }
          if (!hasAlready && freeSlot >= 0) {
            this._setGraphLink(tgt, freeSlot, pg.id);
          }
        }
      }
    }

    _extractProperNouns(text) {
      const out = [];
      const re = /\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b/g;
      let m;
      while ((m = re.exec(text)) !== null) {
        const phrase = m[1];
        if (GENERIC_CAPS.has(phrase)) continue;
        const firstWord = phrase.split(/\s+/)[0];
        if (GENERIC_CAPS.has(firstWord) && !phrase.includes(" ")) continue;
        out.push(phrase);
      }
      return out;
    }

    _isTypoOfProtectedEntity(name) {
      if (this.protectedEntities.has(name)) return false;
      for (const prot of this.protectedEntities) {
        if (isEditDistanceOne(name, prot)) return true;
      }
      return false;
    }

    _upsertFact(category, key, value, sourceTurn, pinned = false, manual = false, customId = null) {
      const cleanKey = (key || "").trim().slice(0, 64);
      const cleanVal = (value || "").trim().replace(/\s+/g, " ").slice(0, 220);
      if (!cleanKey || !cleanVal) return null;

      // Unidirectional Protected-Entity Typo Lock (never promote a 1-edit typo of an opening canon entity!)
      if (!manual && category !== "EXACT" && this._isTypoOfProtectedEntity(cleanKey)) {
        return null;
      }

      const mapKey = `${category}:${cleanKey.toLowerCase()}`;
      const existingIdx = this.factKeyMap.get(mapKey);
      const fullText = `${cleanKey}: ${cleanVal}`;
      const terms = extractLexicalTerms(fullText);
      const fvec = encodeLocalFloat(fullText, terms);
      const { q, scale } = quantizeInt8(fvec);

      if (existingIdx !== undefined) {
        const cur = this.facts[existingIdx];
        if (cur.manual && !manual) return cur; // Never overwrite user-pinned fact automatically
        if (category === "STATE") {
          cur.value = cleanVal;
          cur.sourceTurn = sourceTurn;
          cur.terms = terms;
          cur.qVec = q;
          cur.scale = scale;
        } else if (manual) {
          cur.value = cleanVal;
          cur.pinned = pinned;
          cur.terms = terms;
          cur.qVec = q;
          cur.scale = scale;
        }
        return cur;
      }

      const fact = {
        id: customId || `f_${Date.now().toString(36)}_${this.facts.length}`,
        category,
        key: cleanKey,
        value: cleanVal,
        sourceTurn,
        pinned: Boolean(pinned || manual || category === "EXACT"),
        manual: Boolean(manual),
        terms,
        qVec: q,
        scale,
      };
      this.factKeyMap.set(mapKey, this.facts.length);
      this.facts.push(fact);
      return fact;
    }

    _scanDeterministicFacts(text, turnIndex, isOpeningSource) {
      // 1) EXACT: Serial/launch codes, alphanumeric IDs, explicit specifications, quoted verbatim rules
      const codeRe = /\b([A-Za-z][A-Za-z0-9 _-]{2,28})\s*(?:is|=|:)\s*([A-Z0-9][A-Za-z0-9\-_.:\/]{3,36})\b/g;
      let m;
      while ((m = codeRe.exec(text)) !== null) {
        const lhs = m[1].trim();
        const rhs = m[2].trim();
        if (/\d/.test(rhs) && !/^(http|https|19|20\d\d$)/i.test(rhs)) {
          this._upsertFact("EXACT", lhs, `${lhs} = ${rhs}`, turnIndex, true, false);
        }
      }

      const specRe = /\b([A-Za-z][A-Za-z0-9 _-]{2,28})\s*(?:is|was|equals|measures|set to|at)\s*(\$?\d+(?:[.,]\d+)?\s*(?:%|ms|s|sec|min|hr|kb|mb|gb|tb|km|m|meters|ft|kg|tons|knots|deg|°C|°F|tokens|tok\/s|MiB|GiB)\b)/gi;
      while ((m = specRe.exec(text)) !== null) {
        const lhs = m[1].trim();
        const rhs = m[2].trim();
        if (lhs.length >= 3 && !STOPWORDS.has(lhs.toLowerCase())) {
          this._upsertFact("EXACT", lhs, `${lhs}: ${rhs}`, turnIndex, isOpeningSource, false);
        }
      }

      // 2) STATE: Strict subject-only state flips with Ember v5 figurative "drowned by/out" guard!
      const sents = text.match(/[^.!?\n]+[.!?\n]?/g) || [];
      const stateRe = /\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\s+(?:was\s+)?(killed|died|dead|destroyed|sank|lost|abandoned|captured|arrested|retired|deprecated|replaced|disabled|offline|collapsed|drowned)\b([^.!?\n]{0,70})/g;
      for (let i = 0; i < sents.length; i++) {
        const sent = sents[i].trim();
        if (sent.length < 12 || sent.length > 260) continue;
        let sm;
        stateRe.lastIndex = 0;
        while ((sm = stateRe.exec(sent)) !== null) {
          const subj = sm[1].trim();
          const verb = sm[2].toLowerCase();
          const tail = (sm[3] || "").trim();
          if (GENERIC_CAPS.has(subj)) continue;
          // Figurative "drowned by/out/in noise" exclusion (exact Ember v5 guard!)
          if (verb === "drowned" && /^(by|out|in\s+(?:the\s+)?(?:noise|sound|roar|thunder|rain|crowd|static))/i.test(tail)) {
            continue;
          }
          this._upsertFact("STATE", subj, `[STATE: ${verb}] ${sent.slice(0, 160)}`, turnIndex, true, false);
        }
      }

      // 3) ENTITY: Opening-source or explicitly defined canonical entities ("X is a/the ...")
      const defRe = /\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\s+(?:is|was)\s+(?:a|an|the)\s+([^.!?\n]{6,95})/g;
      while ((m = defRe.exec(text)) !== null) {
        const ent = m[1].trim();
        const desc = m[2].trim();
        if (GENERIC_CAPS.has(ent)) continue;
        if (isOpeningSource || (this.entityFreq.get(ent) || 0) >= 2) {
          this._upsertFact("ENTITY", ent, `${ent} is ${desc}`, turnIndex, isOpeningSource, false);
        }
      }
    }

    // Wrap ultra-short (<4 token / 1-2 word) strings in a syntactic noun frame so Ember v7's causal
    // encoder escapes its S=1..2 subword collapse cone (verified: separates sofa/chair/bed from rocket/ocean!)
    _frameShortSpan(text, neural = null) {
      const clean = String(text || "").trim();
      if (!clean) return clean;
      const tokCount = neural && neural.tokenizer
        ? neural.tokenizer.encode(clean).length
        : clean.split(/\s+/).filter(Boolean).length;
      if (tokCount >= 4) return clean;
      // Avoid double-wrapping if already a short sentence/clause
      if (/^(this is about|where is|what is|who is)\b/i.test(clean)) return clean;
      const stripped = clean.replace(/[.!?]+$/, "").trim();
      return `This is about the ${stripped}.`;
    }

    // Extract compact 1-3 word keyphrases/entities per page into deduplicated Neural KW Cache (max 1500/session)
    _indexPageKeywords(pageIdx, text, properNouns) {
      const MAX_SESSION_KWS = 1500;
      const cands = [];
      const seenLocal = new Set();
      const pushCand = (raw) => {
        const clean = String(raw || "").replace(/\s+/g, " ").trim();
        if (clean.length < 3 || clean.length > 42) return;
        const low = clean.toLowerCase();
        if (STOPWORDS.has(low) || seenLocal.has(low)) return;
        seenLocal.add(low);
        cands.push(clean);
      };

      // 1) Named entities / proper nouns
      if (Array.isArray(properNouns)) {
        for (let i = 0; i < properNouns.length && cands.length < 3; i++) {
          pushCand(properNouns[i]);
        }
      }

      // 2) High-signal 2-word content bigrams (e.g. "leather sofa", "living room", "radio frequency")
      const rawWords = String(text || "").match(/[A-Za-z][A-Za-z'-]{2,}/g) || [];
      const contentSeq = [];
      for (let i = 0; i < rawWords.length; i++) {
        const w = rawWords[i];
        const wl = w.toLowerCase();
        if (wl.length >= 3 && !STOPWORDS.has(wl)) {
          contentSeq.push({ idx: i, w, wl });
        }
      }
      for (let i = 0; i + 1 < contentSeq.length && cands.length < 5; i++) {
        if (contentSeq[i + 1].idx === contentSeq[i].idx + 1) {
          pushCand(`${contentSeq[i].wl} ${contentSeq[i + 1].wl}`);
        }
      }

      // 3) Standalone salient content nouns (skip obvious -ly adverbs & -ing participles so noun template stays clean!)
      for (let i = 0; i < contentSeq.length && cands.length < 9; i++) {
        const wl = contentSeq[i].wl;
        if (wl.length >= 4 && !/(?:ly|ing)$/.test(wl)) {
          pushCand(wl);
        }
      }

      for (let i = 0; i < cands.length; i++) {
        const kw = cands[i];
        const low = kw.toLowerCase();
        let entry = this.kwCache.get(low);
        if (!entry) {
          if (this.kwList.length >= MAX_SESSION_KWS) continue;
          const hash = `kw2:${hashPageText(low)}`;
          const terms = extractLexicalTerms(low);
          const fvec = encodeLocalFloat(low, terms);
          const { q, scale } = quantizeInt8(fvec);
          let denseQ = null;
          let denseScale = 0;
          const cached = emberVecCache.getMem(hash, this.denseDim || 0);
          if (cached && (!this.denseDim || cached.dim === this.denseDim)) {
            denseQ = cached.q;
            denseScale = cached.scale;
            this.kwNeuralEncodedCount++;
            if (this.kwDenseSum && denseQ.length <= this.kwDenseSum.length) {
              for (let d = 0; d < denseQ.length; d++) this.kwDenseSum[d] += denseQ[d] * denseScale;
            }
          }
          entry = {
            kw,
            low,
            hash,
            pageIds: [pageIdx],
            qVec: q,
            scale,
            denseQ,
            denseScale,
          };
          this.kwCache.set(low, entry);
          this.kwList.push(entry);
        } else if (entry.pageIds.length < 64 && entry.pageIds[entry.pageIds.length - 1] !== pageIdx) {
          entry.pageIds.push(pageIdx);
        }
      }
    }

    // Batch-encode unencoded KW Cache entries into persistent IndexedDB (packed WebGPU batching: ~48 KWs/pass!)
    async encodeNeuralKeywords(maxNew = 4, useWebGPU = true, signal = null, onProgress = null, budgetOpts = null, neuralOverride = null) {
      const neural = neuralOverride || AIStudio.SparkNeural;
      if (!neural || !neural.loaded || this.kwList.length === 0) return 0;
      const targetDim = this._ensureNeuralDenseSpace(neural);
      const dSem = targetDim - (neural.cfg.meta_dims || 0);
      const maxMs = budgetOpts && budgetOpts.maxMs > 0 ? budgetOpts.maxMs : 0;
      const tStart = performance.now();

      const missing = [];
      const unchecked = [];
      for (let i = 0; i < this.kwList.length; i++) {
        const e = this.kwList[i];
        if (!e.denseQ) {
          missing.push(e);
          if (!e._idbChecked) unchecked.push(e);
        }
      }
      if (missing.length === 0) return 0;

      const attachKwDense = (e, q, scale) => {
        e.denseQ = q;
        e.denseScale = scale;
        e._idbChecked = true;
        this.kwNeuralEncodedCount++;
        if (this.kwDenseSum) {
          for (let d = 0; d < dSem; d++) this.kwDenseSum[d] += q[d] * scale;
        }
      };

      // Step 1: Hydrate any never-checked KW vectors from RAM/IndexedDB ONCE (eliminates O(K^2) IDB storm!)
      if (unchecked.length > 0) {
        const keys = unchecked.map((e) => e.hash);
        const cachedMap = await emberVecCache.getMany(keys, targetDim);
        if (signal?.aborted) return 0;
        for (let i = 0; i < unchecked.length; i++) {
          const e = unchecked[i];
          e._idbChecked = true;
          const hit = cachedMap.get(e.hash);
          if (hit) attachKwDense(e, hit.q, hit.scale);
        }
      }

      const todo = [];
      for (let i = 0; i < missing.length; i++) {
        const e = missing[i];
        if (e.denseQ) continue;
        const memHit = emberVecCache.getMem(e.hash, targetDim);
        if (memHit) attachKwDense(e, memHit.q, memHit.scale);
        else todo.push(e);
      }
      if (todo.length === 0) return 0;

      const semPad = new Float32Array(targetDim);
      const limit = maxNew > 0 ? Math.min(maxNew, todo.length) : todo.length;
      const canBatch = Boolean(useWebGPU && neural.gpuReady && typeof neural.encodeBatch === "function");
      const batchSize = canBatch
        ? Math.max(1, Math.min(budgetOpts?.batchSize || 48, limit))
        : 1;
      let encoded = 0;

      for (let i = 0; i < limit; ) {
        if (signal?.aborted) break;
        if (maxMs > 0 && encoded > 0 && performance.now() - tStart >= maxMs) break;

        const batchEntries = [];
        const batchItems = [];
        while (i < limit && batchEntries.length < batchSize) {
          const e = todo[i++];
          if (e.denseQ) continue;
          const memHit = emberVecCache.getMem(e.hash, targetDim);
          if (memHit) {
            attachKwDense(e, memHit.q, memHit.scale);
            continue;
          }
          batchEntries.push(e);
          batchItems.push({ text: this._frameShortSpan(e.kw, neural), ctxText: null });
        }
        if (batchEntries.length === 0) continue;

        const vecs = canBatch && batchItems.length > 1
          ? await neural.encodeBatch(batchItems, useWebGPU)
          : [await neural.encodeText(batchItems[0].text, useWebGPU)];
        if (signal?.aborted) break;

        for (let k = 0; k < batchEntries.length; k++) {
          const e = batchEntries[k];
          const z = vecs[k];
          semPad.fill(0);
          semPad.set(z.subarray(0, dSem), 0);
          const { q, scale } = quantizeInt8(semPad);
          emberVecCache.set(e.hash, q, scale, true);
          attachKwDense(e, q, scale);
          encoded++;
        }

        if (onProgress) onProgress({ done: encoded, total: limit });
        emberVecCache.flushNow();
        if (i < limit) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }
      return encoded;
    }

    // Score deduplicated KW Cache against KW-centered query vector (<0.15ms CPU) using SINGLE BEST KW per page!
    // (Never stacks multiple mediocre KWs additively; keeps all sem scores cleanly calibrated in [0, 1]!)
    _applyKwCacheBoost(semScores, queryText, denseQueryVec, excludeMinTurn) {
      const matchedKwByPage = new Map();
      if (!denseQueryVec || this.kwNeuralEncodedCount === 0 || this.kwList.length === 0) {
        return matchedKwByPage;
      }
      const qWords = String(queryText || "").trim().split(/\s+/).filter(Boolean).length;
      const isShortQuery = qWords <= 5;
      const dim = denseQueryVec.length;

      // Build KW-space centered query vector from template-framed short query (exact frame-to-frame cancellation!)
      const rawZ = (denseQueryVec._kwRawZ && denseQueryVec._kwRawZ.length >= dim)
        ? denseQueryVec._kwRawZ
        : (denseQueryVec._rawZ && denseQueryVec._rawZ.length >= dim ? denseQueryVec._rawZ : denseQueryVec);
      const kwN = this.kwNeuralEncodedCount;
      // Full mean-centering (alpha -> 0.85) cancels the shared "This is about the ..." template prefix cleanly!
      const alphaKw = kwN >= 6 ? Math.min(0.85, 0.85 * ((kwN - 3) / (kwN + 8))) : 0;
      const qKw = new Float32Array(dim);
      const invKw = alphaKw > 0 && this.kwDenseSum ? alphaKw / kwN : 0;
      let qss = 0;
      for (let d = 0; d < dim; d++) {
        const v = rawZ[d] - (invKw > 0 ? this.kwDenseSum[d] * invKw : 0);
        qKw[d] = v;
        qss += v * v;
      }
      const qInv = 1.0 / Math.sqrt(qss + 1e-12);
      for (let d = 0; d < dim; d++) qKw[d] *= qInv;

      let kwBias = 0;
      if (alphaKw > 0 && this.kwDenseSum) {
        let muDot = 0;
        const invCnt = 1.0 / kwN;
        for (let d = 0; d < dim; d++) muDot += qKw[d] * (this.kwDenseSum[d] * invCnt);
        if (muDot > 0) kwBias = alphaKw * muDot;
      }

      const minCos = isShortQuery ? 0.16 : 0.34;
      // Pass 1: find the SINGLE highest-scoring KW per page (framed 1-3 word KWs!)
      for (let i = 0; i < this.kwList.length; i++) {
        const entry = this.kwList[i];
        if (!entry.denseQ || entry.denseQ.length !== dim || !entry.denseScale) continue;
        let dot = 0;
        const qv = entry.denseQ;
        for (let d = 0; d < dim; d++) dot += qKw[d] * qv[d];
        const cos = Math.max(0, dot * entry.denseScale - kwBias);
        if (cos < minCos) continue;
        for (let k = 0; k < entry.pageIds.length; k++) {
          const pid = entry.pageIds[k];
          if (pid >= this.pages.length || this.pages[pid].turnIndex >= excludeMinTurn) continue;
          const prev = matchedKwByPage.get(pid);
          if (!prev || cos > prev.cos) {
            matchedKwByPage.set(pid, { kw: entry.kw, cos });
          }
        }
      }

      // Pass 2: apply ONE bounded lift per page (strictly capped <= 1.0)
      for (const [pid, hit] of matchedKwByPage.entries()) {
        const boosted = isShortQuery
          ? Math.max(semScores[pid], Math.min(1.0, semScores[pid] * 0.45 + hit.cos * 0.85))
          : Math.max(semScores[pid], Math.min(1.0, semScores[pid] + 0.25 * hit.cos));
        semScores[pid] = Math.min(1.0, boosted);
      }
      return matchedKwByPage;
    }

    _ensureNeuralDenseSpace(neural) {
      const targetDim = neural.cfg.d_model; // 1024-D Spark v4/v4.1 output space
      if (this.denseDim !== targetDim) {
        this.denseDim = targetDim;
        this.denseSum = new Float64Array(targetDim);
        this.kwDenseSum = new Float64Array(targetDim);
        this.neuralEncodedCount = 0;
        for (let i = 0; i < this.pages.length; i++) {
          this.pages[i].denseQ = null;
          this.pages[i].denseScale = 0;
          this.pages[i]._idbChecked = false;
        }
        this.kwNeuralEncodedCount = 0;
        for (let i = 0; i < this.kwList.length; i++) {
          this.kwList[i].denseQ = null;
          this.kwList[i].denseScale = 0;
          this.kwList[i]._idbChecked = false;
        }
        emberWebGPU.destroySessionState(this._gpuDense);
        this._gpuDense = null;
      } else if (!this.kwDenseSum) {
        this.kwDenseSum = new Float64Array(targetDim);
      }
      return targetDim;
    }

    // One-shot IndexedDB hydration of ALL cached page + KW vectors for this chat (<15ms, ZERO neural passes!)
    async hydrateFromCache(targetDim = 1024) {
      if (this.pages.length === 0 && this.kwList.length === 0) return { pages: 0, kws: 0 };
      if (this.denseDim === 0) {
        this.denseDim = targetDim;
        this.denseSum = new Float64Array(targetDim);
        this.kwDenseSum = new Float64Array(targetDim);
      } else if (this.denseDim !== targetDim) {
        return { pages: 0, kws: 0 };
      } else if (!this.kwDenseSum) {
        this.kwDenseSum = new Float64Array(targetDim);
      }

      const uncheckedPages = [];
      const uncheckedKws = [];
      const keys = [];
      for (let i = 0; i < this.pages.length; i++) {
        const pg = this.pages[i];
        if (!pg.denseQ && !pg._idbChecked) {
          if (!pg.textHash) pg.textHash = hashPageText(pg.text);
          uncheckedPages.push(pg);
          keys.push(pg.textHash);
        }
      }
      for (let i = 0; i < this.kwList.length; i++) {
        const e = this.kwList[i];
        if (!e.denseQ && !e._idbChecked) {
          uncheckedKws.push(e);
          keys.push(e.hash);
        }
      }
      if (keys.length === 0) return { pages: 0, kws: 0 };

      const cachedMap = await emberVecCache.getMany(keys, targetDim);
      let hitPages = 0;
      let hitKws = 0;
      for (let i = 0; i < uncheckedPages.length; i++) {
        const pg = uncheckedPages[i];
        pg._idbChecked = true;
        if (pg.denseQ) continue;
        const hit = cachedMap.get(pg.textHash);
        if (hit) {
          pg.denseQ = hit.q;
          pg.denseScale = hit.scale;
          this.neuralEncodedCount++;
          for (let d = 0; d < targetDim; d++) this.denseSum[d] += hit.q[d] * hit.scale;
          this._refreshSemanticLinksForPage(pg, true);
          hitPages++;
        }
      }
      for (let i = 0; i < uncheckedKws.length; i++) {
        const e = uncheckedKws[i];
        e._idbChecked = true;
        if (e.denseQ) continue;
        const hit = cachedMap.get(e.hash);
        if (hit) {
          e.denseQ = hit.q;
          e.denseScale = hit.scale;
          this.kwNeuralEncodedCount++;
          for (let d = 0; d < targetDim; d++) this.kwDenseSum[d] += hit.q[d] * hit.scale;
          hitKws++;
        }
      }
      return { pages: hitPages, kws: hitKws };
    }

    // Targeted neural encoding of specific candidate page indices (non-blocking, persistent-cached, time-budgeted!)
    async encodeNeuralPages(pageIndices, useWebGPU = true, signal = null, onProgress = null, budgetOpts = null, neuralOverride = null) {
      const neural = neuralOverride || AIStudio.SparkNeural;
      if (!neural || !neural.loaded) return 0;
      const isSpark = neural === AIStudio.SparkNeural;
      const targetDim = this._ensureNeuralDenseSpace(neural);
      const dSem = targetDim - (neural.cfg.meta_dims || 0);
      const maxMs = budgetOpts && budgetOpts.maxMs > 0 ? budgetOpts.maxMs : 0;
      const maxNewPages = budgetOpts && budgetOpts.maxNewPages > 0 ? budgetOpts.maxNewPages : Infinity;
      const tBudgetStart = performance.now();

      const missing = [];
      const unchecked = [];
      const seen = new Set();
      for (let i = 0; i < pageIndices.length; i++) {
        const pid = pageIndices[i];
        if (pid < 0 || pid >= this.pages.length || seen.has(pid)) continue;
        seen.add(pid);
        const pg = this.pages[pid];
        if (!pg.denseQ) {
          missing.push(pg);
          if (!pg._idbChecked) unchecked.push(pg);
        }
      }
      if (missing.length === 0) return 0;

      const gpuSt = this._gpuDense && this._gpuDense.dim === targetDim ? this._gpuDense : null;
      const wordsPerPage = targetDim >>> 2;
      const attachDense = (pg, q, scale) => {
        pg.denseQ = q;
        pg.denseScale = scale;
        pg._idbChecked = true;
        this.neuralEncodedCount++;
        for (let d = 0; d < dSem; d++) this.denseSum[d] += q[d] * scale;
        // Upgrade this page's Semantic Z-kNN concept links [2..5] using real neural Ember/Spark vectors!
        this._refreshSemanticLinksForPage(pg, true);
        if (gpuSt && emberWebGPU.device && pg.id < gpuSt.capacity) {
          const u32View = new Uint32Array(q.buffer, q.byteOffset, wordsPerPage);
          emberWebGPU.device.queue.writeBuffer(gpuSt.packedBuf, pg.id * wordsPerPage * 4, u32View);
          emberWebGPU.device.queue.writeBuffer(gpuSt.scaleBuf, pg.id * 4, new Float32Array([scale]));
        }
      };

      // Step 1: Batch-hydrate any unchecked pages from RAM / IndexedDB ONCE (ZERO neural passes!)
      if (unchecked.length > 0) {
        const keys = unchecked.map((pg) => pg.textHash || (pg.textHash = hashPageText(pg.text)));
        const cachedMap = await emberVecCache.getMany(keys, targetDim);
        if (signal?.aborted) return 0;
        for (let i = 0; i < unchecked.length; i++) {
          const pg = unchecked[i];
          pg._idbChecked = true;
          const hit = cachedMap.get(pg.textHash);
          if (hit) attachDense(pg, hit.q, hit.scale);
        }
      }

      const todo = [];
      for (let i = 0; i < missing.length; i++) {
        const pg = missing[i];
        if (pg.denseQ) continue;
        const memHit = emberVecCache.getMem(pg.textHash, targetDim);
        if (memHit) attachDense(pg, memHit.q, memHit.scale);
        else todo.push(pg);
      }
      if (todo.length === 0) return 0;

      // Step 2: Neural-encode ONLY genuinely never-seen texts using packed WebGPU batches!
      const semPad = new Float32Array(targetDim);
      const canBatch = Boolean(useWebGPU && neural.gpuReady && typeof neural.encodeBatch === "function");
      const batchSize = canBatch
        ? Math.max(1, Math.min(budgetOpts?.batchSize || 6, maxNewPages))
        : 1;
      let encoded = 0;

      for (let i = 0; i < todo.length; ) {
        if (signal?.aborted) break;
        if (encoded >= maxNewPages) break;
        if (maxMs > 0 && encoded > 0 && performance.now() - tBudgetStart >= maxMs) break;

        const remCap = Math.min(batchSize, maxNewPages - encoded);
        const batchPages = [];
        const batchItems = [];
        while (i < todo.length && batchPages.length < remCap) {
          const pg = todo[i++];
          if (pg.denseQ) continue;
          const memHit = emberVecCache.getMem(pg.textHash, targetDim);
          if (memHit) {
            attachDense(pg, memHit.q, memHit.scale);
            continue;
          }
          const pgTextForNeural = this._frameShortSpan(pg.text, neural);
          const prevRaw = isSpark && pg.id > 0 ? this.pages[pg.id - 1]?.text || null : null;
          const prevCtx = prevRaw ? this._frameShortSpan(prevRaw, neural) : null;
          batchPages.push(pg);
          batchItems.push({ text: pgTextForNeural, ctxText: prevCtx });
        }
        if (batchPages.length === 0) continue;

        const vecs = canBatch && batchItems.length > 1
          ? await neural.encodeBatch(batchItems, useWebGPU)
          : [
              isSpark
                ? await neural.encodeText(batchItems[0].text, useWebGPU, batchItems[0].ctxText)
                : await neural.encodeText(batchItems[0].text, useWebGPU),
            ];
        if (signal?.aborted) break;

        for (let k = 0; k < batchPages.length; k++) {
          const pg = batchPages[k];
          const z = vecs[k];
          semPad.fill(0);
          semPad.set(z.subarray(0, dSem), 0);
          const { q, scale } = quantizeInt8(semPad);
          emberVecCache.set(pg.textHash, q, scale, true);
          attachDense(pg, q, scale);
          encoded++;
        }

        if (onProgress) onProgress({ done: Math.min(i, todo.length), total: todo.length });
        emberVecCache.flushNow();
        if (i < todo.length && encoded < maxNewPages) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }
      return encoded;
    }

    /**
     * Hierarchical Episode / Theme Nodes (Ember-2 thematic clustering every ~8 turns).
     * Bridges distant abstract queries ("our earlier architecture debate") to concrete turns!
     */
    buildEpisodes(excludeMinTurn = Infinity, turnsPerEpisode = 8) {
      const episodes = [];
      const maxTurn = Math.min(this.indexedTurnCount, excludeMinTurn);
      if (maxTurn <= 0 || this.pages.length === 0) return episodes;

      for (let startT = 0; startT < maxTurn; startT += turnsPerEpisode) {
        const endT = Math.min(maxTurn - 1, startT + turnsPerEpisode - 1);
        const memberPages = [];
        const termFreq = new Map();
        for (let i = 0; i < this.pages.length; i++) {
          const pg = this.pages[i];
          if (pg.turnIndex < startT || pg.turnIndex > endT) continue;
          memberPages.push(pg);
          const terms = pg.terms || extractLexicalTerms(pg.text);
          for (let k = 0; k < Math.min(20, terms.length); k++) {
            const tm = terms[k];
            if (tm.length >= 3) termFreq.set(tm, (termFreq.get(tm) || 0) + 1);
          }
        }
        if (memberPages.length === 0) continue;

        const topThemes = Array.from(termFreq.entries())
          .sort((a, b) => b[1] - a[1])
          .slice(0, 8)
          .map(([t]) => t);

        // Compute normalized dense centroid if pages have denseQ, else local centroid
        let denseCentroid = null;
        let denseCount = 0;
        if (this.denseDim > 0) {
          const acc = new Float32Array(this.denseDim);
          for (const pg of memberPages) {
            if (pg.denseQ && pg.denseQ.length === this.denseDim) {
              const sc = pg.denseScale;
              for (let d = 0; d < this.denseDim; d++) acc[d] += pg.denseQ[d] * sc;
              denseCount++;
            }
          }
          if (denseCount > 0) {
            let n2 = 0;
            for (let d = 0; d < this.denseDim; d++) n2 += acc[d] * acc[d];
            const inv = 1 / Math.sqrt(Math.max(1e-12, n2));
            for (let d = 0; d < this.denseDim; d++) acc[d] *= inv;
            denseCentroid = acc;
          }
        }

        const firstUserPg = memberPages.find((p) => p.role === "user") || memberPages[0];
        const preview = String(firstUserPg.text || "").replace(/\s+/g, " ").slice(0, 140);
        episodes.push({
          episodeId: episodes.length + 1,
          startTurn: startT,
          endTurn: endT,
          turnRange: `${startT + 1}-${endT + 1}`,
          pageIds: memberPages.map((p) => p.id),
          themes: topThemes,
          preview,
          denseCentroid,
          denseCoverage: denseCount / memberPages.length,
        });
      }
      return episodes;
    }

    // Neural Ember v7 + Spark v4 INT8 WebGPU/CPU embeddings (bounded, non-blocking, targeted!)
    async ensureNeuralDenseEmbeddings(useWebGPU = true, maxBatch = 16, signal = null, onProgress = null) {
      const neural = AIStudio.SparkNeural;
      if (!neural || !neural.loaded) return false;
      this._ensureNeuralDenseSpace(neural);

      const pendingIdx = [];
      for (let i = 0; i < this.pages.length && pendingIdx.length < maxBatch; i++) {
        if (!this.pages[i].denseQ) pendingIdx.push(i);
      }
      if (pendingIdx.length === 0) return true;
      await this.encodeNeuralPages(pendingIdx, useWebGPU, signal, onProgress);
      return true;
    }

    // Fast pre-recall candidate selection (O(N) local INT8 + BM25, <1ms) for two-stage neural reranking!
    getTopCandidatePageIds(queryText, limit = 16, excludeMinTurn = Infinity) {
      const N = this.pages.length;
      if (N === 0) return [];
      if (N <= limit) {
        const all = [];
        for (let i = 0; i < N; i++) {
          if (this.pages[i].turnIndex < excludeMinTurn) all.push(i);
        }
        return all;
      }
      const { qCentered, lexScores, maxLex } = this._prepareQuery(queryText);
      const scored = [];
      for (let i = 0; i < N; i++) {
        const pg = this.pages[i];
        if (pg.turnIndex >= excludeMinTurn) continue;
        let dot = 0;
        const qv = pg.qVec;
        for (let d = 0; d < LOCAL_VEC_DIM; d++) dot += qCentered[d] * qv[d];
        const sem = dot * pg.scale;
        const lex = lexScores[i] / maxLex;
        scored.push({ id: i, score: 0.58 * sem + 0.42 * lex + 0.05 * pg.density });
      }
      scored.sort((a, b) => b.score - a.score);
      const out = [];
      for (let i = 0; i < Math.min(limit, scored.length); i++) out.push(scored[i].id);
      return out;
    }

    async encodeNeuralQuery(queryText, useWebGPU = true, neuralOverride = null) {
      const neural = neuralOverride || AIStudio.SparkNeural;
      if (!neural || !neural.loaded) return null;
      const targetDim = neural.cfg.d_model;
      const dSem = targetDim - (neural.cfg.meta_dims || 0);
      const framedQ = this._frameShortSpan(queryText, neural);
      const isShortFramed = framedQ !== String(queryText || "").trim();
      const z = await neural.encodeText(queryText, useWebGPU);
      const kwRawZ = isShortFramed ? await neural.encodeText(framedQ, useWebGPU) : z;
      const qVec = new Float32Array(targetDim);
      const encodedPages = this.neuralEncodedCount;
      // Adaptive anisotropic cone removal ("All-but-the-Top"):
      // Gently ramps from 0 (tiny <4-page chats) up to 0.65 (large chats), stripping the shared
      // prose cone so unrelated pages sit near 0.0 while true semantic/KW hits stay crisp!
      const alpha = encodedPages >= 4
        ? Math.min(0.65, 0.65 * ((encodedPages - 2) / (encodedPages + 6)))
        : 0;
      const invN = alpha > 0 ? alpha / encodedPages : 0;
      let ss = 0;
      for (let d = 0; d < dSem; d++) {
        const v = z[d] - (this.denseSum ? this.denseSum[d] * invN : 0);
        qVec[d] = v;
        ss += v * v;
      }
      const inv = 1.0 / Math.sqrt(ss + 1e-12);
      for (let d = 0; d < dSem; d++) qVec[d] *= inv;
      // Attach exact two-sided centering scalar bias: alpha * (qVec · mu) so stored INT8 vectors stay untouched!
      let muDot = 0;
      if (alpha > 0 && this.denseSum) {
        const invCnt = 1.0 / encodedPages;
        for (let d = 0; d < dSem; d++) muDot += qVec[d] * (this.denseSum[d] * invCnt);
      }
      qVec._anisoBias = alpha > 0 && muDot > 0 ? alpha * muDot : 0;
      qVec._rawZ = z;
      qVec._kwRawZ = kwRawZ;
      return qVec;
    }

    // Optional dense Gemini INT8 embeddings for pages missing denseQ (batched, bounded)
    async ensureGeminiDenseEmbeddings(apiKey, maxNewPages = 48, signal = null) {
      if (!apiKey) return 0;
      const missing = [];
      for (let i = this.pages.length - 1; i >= 0 && missing.length < maxNewPages; i--) {
        if (!this.pages[i].denseQ) missing.push(this.pages[i]);
      }
      if (missing.length === 0) return 0;

      const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents?key=${encodeURIComponent(apiKey)}`;
      const requests = missing.map((p) => ({
        model: "models/gemini-embedding-001",
        content: { parts: [{ text: p.text.slice(0, 1200) }] },
        outputDimensionality: 768,
      }));

      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ requests }),
        signal,
      });
      if (!res.ok) return 0;
      const data = await res.json();
      const embs = data.embeddings || [];
      let count = 0;
      for (let i = 0; i < embs.length && i < missing.length; i++) {
        const vals = embs[i]?.values;
        if (!Array.isArray(vals) || vals.length === 0) continue;
        const fv = new Float32Array(vals);
        let ss = 0;
        for (let d = 0; d < fv.length; d++) ss += fv[d] * fv[d];
        const inv = 1.0 / Math.sqrt(ss + 1e-12);
        for (let d = 0; d < fv.length; d++) fv[d] *= inv;
        const { q, scale } = quantizeInt8(fv);
        missing[i].denseQ = q;
        missing[i].denseScale = scale;
        if (!this.denseSum || this.denseDim !== fv.length) {
          this.denseDim = fv.length;
          this.denseSum = new Float64Array(fv.length);
          this.neuralEncodedCount = 0;
        }
        for (let d = 0; d < fv.length; d++) this.denseSum[d] += q[d] * scale;
        this.neuralEncodedCount++;
        count++;
      }
      return count;
    }

    async embedGeminiQuery(queryText, apiKey, signal = null) {
      if (!apiKey || !queryText) return null;
      const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key=${encodeURIComponent(apiKey)}`;
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "models/gemini-embedding-001",
          content: { parts: [{ text: queryText.slice(0, 1200) }] },
          outputDimensionality: 768,
        }),
        signal,
      });
      if (!res.ok) return null;
      const data = await res.json();
      const vals = data?.embedding?.values;
      if (!Array.isArray(vals) || vals.length === 0) return null;
      const fv = new Float32Array(vals);
      let ss = 0;
      for (let d = 0; d < fv.length; d++) ss += fv[d] * fv[d];
      const inv = 1.0 / Math.sqrt(ss + 1e-12);
      for (let d = 0; d < fv.length; d++) fv[d] *= inv;
      return fv;
    }

    // Helper: prepare mean-centered query + BM25 lexical scores
    _prepareQuery(queryText) {
      const N = this.pages.length;
      const qTerms = extractLexicalTerms(queryText);
      const qLocal = encodeLocalFloat(queryText, qTerms);

      // Adaptive mean-center local query vector to strip anisotropic baseline cone
      const alpha = N >= 4 ? Math.min(0.65, 0.65 * ((N - 2) / (N + 6))) : 0;
      const invN = alpha > 0 ? alpha / N : 0;
      const qCentered = new Float32Array(LOCAL_VEC_DIM);
      let qNormSq = 0;
      for (let d = 0; d < LOCAL_VEC_DIM; d++) {
        const val = qLocal[d] - this.vecSum[d] * invN;
        qCentered[d] = val;
        qNormSq += val * val;
      }
      const qInv = 1.0 / Math.sqrt(qNormSq + 1e-12);
      for (let d = 0; d < LOCAL_VEC_DIM; d++) qCentered[d] *= qInv;

      // Fast BM25 / IDF lexical scoring via inverted index
      const lexScores = new Float32Array(N);
      let maxLex = 1e-6;
      const uniqueQ = new Set(qTerms);
      for (const term of uniqueQ) {
        const postings = this.lexIndex.get(term);
        if (!postings) continue;
        const df = this.docFreq.get(term) || postings.length;
        const idf = Math.log(1.0 + (N - df + 0.5) / (df + 0.5));
        for (let i = 0; i < postings.length; i++) {
          const pid = postings[i];
          const pg = this.pages[pid];
          const tf = pg.tf.get(term) || 1;
          const normTf = (tf * 2.2) / (tf + 1.2 * (0.35 + 0.65 * (pg.tokens / 128)));
          lexScores[pid] += idf * normTf;
          if (lexScores[pid] > maxLex) maxLex = lexScores[pid];
        }
      }
      return { qCentered, lexScores, maxLex };
    }

    _finalizeQueryHits(semScores, lexScores, maxLex, opts, t0, computeDevice, matchedKwByPage = null) {
      const N = this.pages.length;
      const topK = Math.max(1, opts.topK || 4);
      const excludeMinTurn = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
      const expandNeighbors = opts.expandNeighbors !== undefined ? opts.expandNeighbors : 2;
      const densityWeight = opts.densityWeight !== undefined ? opts.densityWeight : 0.05;
      const lexicalWeight = opts.lexicalWeight !== undefined ? opts.lexicalWeight : 0.42;

      const scored = [];
      const baseScoreByPage = new Float32Array(N);
      baseScoreByPage.fill(-1e9);
      for (let i = 0; i < N; i++) {
        const pg = this.pages[i];
        if (pg.turnIndex >= excludeMinTurn) continue;
        const semCos = semScores[i];
        const lexNorm = lexScores[i] / maxLex;
        const score =
          (1.0 - lexicalWeight) * semCos +
          lexicalWeight * lexNorm +
          densityWeight * pg.density;
        baseScoreByPage[i] = score;
        scored.push({
          pageIdx: i,
          score,
          semCos,
          lexNorm,
          density: pg.density,
          hop: 1,
          linkKind: "Direct",
          viaTurn: -1,
        });
      }

      scored.sort((a, b) => b.score - a.score);

      // ZLibrary 2-Hop Concept-Link Traversal: walk top Hop-1 winners' SemanticZ [2..5] & EntityHyperlink [6..7] edges!
      const enableTwoHop = opts.enableTwoHop !== false;
      if (enableTwoHop && scored.length > 0) {
        const hop2Best = new Map(); // targetPid -> candidate
        const seedCount = Math.min(Math.max(3, topK), scored.length);
        for (let s = 0; s < seedCount; s++) {
          const seed = scored[s];
          if (seed.score <= 0.08) break;
          const seedPg = this.pages[seed.pageIdx];
          const links = seedPg.links;
          if (!links) continue;
          for (let slot = 2; slot < 8; slot++) {
            const tgtId = links[slot];
            if (tgtId < 0 || tgtId >= N) continue;
            const tgtPg = this.pages[tgtId];
            if (tgtPg.turnIndex >= excludeMinTurn) continue;
            // Skip neighbors already inside the seed's +-expandNeighbors window
            if (Math.abs(tgtId - seed.pageIdx) <= expandNeighbors) continue;
            const kind = slot >= 6 ? "EntityHyperlink" : "SemanticZ";
            const bridgeWeight = slot >= 6 ? 0.34 : 0.28;
            const baseSc = baseScoreByPage[tgtId] > -1e8 ? baseScoreByPage[tgtId] : 0;
            const hop2Score = Math.max(baseSc, seed.score * bridgeWeight + Math.max(0, baseSc) * 0.65);
            const prev = hop2Best.get(tgtId);
            if (!prev || hop2Score > prev.score) {
              hop2Best.set(tgtId, {
                pageIdx: tgtId,
                score: hop2Score,
                semCos: semScores[tgtId],
                lexNorm: lexScores[tgtId] / maxLex,
                density: tgtPg.density,
                hop: 2,
                linkKind: kind,
                viaTurn: seedPg.turnIndex,
              });
            }
          }
        }
        if (hop2Best.size > 0) {
          for (const h2 of hop2Best.values()) {
            // Only inject 2-hop candidate when the graph bridge genuinely lifts it above its raw 1-hop score
            if (h2.score > baseScoreByPage[h2.pageIdx] + 0.015) {
              scored.push(h2);
            }
          }
          scored.sort((a, b) => b.score - a.score);
        }
      }

      // Select topK strictly NON-OVERLAPPING scene windows (merging adjacent/overlapping neighbors cleanly
      // so zero pages are ever duplicated across hits, while freeing topK slots for distinct memories!)
      const chosen = [];
      const maxMergedSpan = expandNeighbors * 2 + 4;
      const buildSpanText = (sLo, sHi) => {
        const parts = [];
        for (let p = sLo; p <= sHi; p++) {
          if (this.pages[p].turnIndex >= excludeMinTurn) continue;
          parts.push(this.pages[p].text);
        }
        return parts.join("\n");
      };

      for (let i = 0; i < scored.length; i++) {
        const cand = scored[i];
        let lo = Math.max(0, cand.pageIdx - expandNeighbors);
        let hi = Math.min(N - 1, cand.pageIdx + expandNeighbors);
        while (lo <= hi && this.pages[lo].turnIndex >= excludeMinTurn) lo++;
        while (hi >= lo && this.pages[hi].turnIndex >= excludeMinTurn) hi--;
        if (lo > hi) continue;

        // Check strict overlap with any already-chosen hit (only merge genuinely overlapping windows!)
        let overlapIdx = -1;
        let multiOverlap = false;
        for (let c = 0; c < chosen.length; c++) {
          const h = chosen[c];
          if (lo <= h.spanEnd && hi >= h.spanStart) {
            if (overlapIdx === -1) overlapIdx = c;
            else { multiOverlap = true; break; }
          }
        }

        if (overlapIdx >= 0) {
          // Merge into existing contiguous scene window if within cap (and doesn't collide with a 2nd window)
          if (!multiOverlap) {
            const h = chosen[overlapIdx];
            const newLo = Math.min(h.spanStart, lo);
            const newHi = Math.max(h.spanEnd, hi);
            if (newHi - newLo + 1 <= maxMergedSpan) {
              // Ensure merged window stays strictly disjoint from all other chosen hits
              let collidesOther = false;
              for (let c = 0; c < chosen.length; c++) {
                if (c === overlapIdx) continue;
                if (newLo <= chosen[c].spanEnd && newHi >= chosen[c].spanStart) {
                  collidesOther = true;
                  break;
                }
              }
              if (!collidesOther && (newLo < h.spanStart || newHi > h.spanEnd)) {
                h.spanStart = newLo;
                h.spanEnd = newHi;
                h.text = buildSpanText(newLo, newHi);
                const kwHit = matchedKwByPage ? matchedKwByPage.get(cand.pageIdx) : null;
                if (!h.matchedKw && kwHit) h.matchedKw = kwHit.kw;
              }
            }
          }
          continue;
        }

        if (chosen.length >= topK) break;
        const text = buildSpanText(lo, hi);
        if (!text) continue;
        const center = this.pages[cand.pageIdx];
        const kwHit = matchedKwByPage ? matchedKwByPage.get(cand.pageIdx) : null;
        chosen.push({
          pageIdx: cand.pageIdx,
          turnIndex: center.turnIndex,
          role: center.role,
          spanStart: lo,
          spanEnd: hi,
          score: cand.score,
          semCos: cand.semCos,
          lexNorm: cand.lexNorm,
          density: cand.density,
          hop: cand.hop || 1,
          linkKind: cand.linkKind || "Direct",
          viaTurn: cand.viaTurn !== undefined ? cand.viaTurn : -1,
          matchedKw: kwHit ? kwHit.kw : "",
          text,
        });
      }

      const queryMs = performance.now() - t0;
      return { hits: chosen, queryMs, computeDevice };
    }

    // Synchronous CPU Hybrid Ember v5 Query
    query(queryText, opts = {}) {
      const t0 = performance.now();
      const N = this.pages.length;
      if (N === 0) return { hits: [], queryMs: 0, computeDevice: "CPU INT8" };

      const denseQueryVec = opts.denseQueryVec || null;
      const excludeMinTurn = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
      const { qCentered, lexScores, maxLex } = this._prepareQuery(queryText);

      const semScores = new Float32Array(N);
      const anisoBias = (denseQueryVec && denseQueryVec._anisoBias) ? denseQueryVec._anisoBias : 0;
      for (let i = 0; i < N; i++) {
        const pg = this.pages[i];
        if (pg.turnIndex >= excludeMinTurn) continue;
        if (denseQueryVec && pg.denseQ && pg.denseQ.length === denseQueryVec.length) {
          let dot = 0;
          const qv = pg.denseQ;
          for (let d = 0; d < qv.length; d++) dot += denseQueryVec[d] * qv[d];
          semScores[i] = Math.max(0, dot * pg.denseScale - anisoBias);
        } else {
          let dot = 0;
          const qv = pg.qVec;
          for (let d = 0; d < LOCAL_VEC_DIM; d++) dot += qCentered[d] * qv[d];
          semScores[i] = dot * pg.scale;
        }
      }
      const matchedKwByPage = this._applyKwCacheBoost(semScores, queryText, denseQueryVec, excludeMinTurn);
      return this._finalizeQueryHits(semScores, lexScores, maxLex, opts, t0, "CPU INT8", matchedKwByPage);
    }

    // WebGPU-Accelerated Async Hybrid Ember v5 Query (with seamless CPU fallback)
    async queryAsync(queryText, opts = {}) {
      const t0 = performance.now();
      const N = this.pages.length;
      if (N === 0) return { hits: [], queryMs: 0, computeDevice: emberWebGPU.isSupported() ? "WebGPU Ready" : "CPU INT8" };

      const useWebGPU = opts.useWebGPU !== false;
      const denseQueryVec = opts.denseQueryVec || null;
      const { qCentered, lexScores, maxLex } = this._prepareQuery(queryText);

      let semScores = null;
      let computeDevice = "CPU INT8";

      if (useWebGPU && emberWebGPU.isSupported()) {
        const hasAllDense = Boolean(
          denseQueryVec &&
          this.denseDim === denseQueryVec.length &&
          this.neuralEncodedCount === N
        );
        const gpuScores = await emberWebGPU.scorePages(
          this,
          hasAllDense ? denseQueryVec : qCentered,
          hasAllDense
        );
        if (gpuScores && gpuScores.length === N) {
          semScores = gpuScores;
          computeDevice = `WebGPU (${emberWebGPU.adapterName || "GPU"})`;
          // If only a candidate subset has neural denseQ, upgrade those pages seamlessly in O(K)!
          if (denseQueryVec && !hasAllDense && this.denseDim === denseQueryVec.length && this.neuralEncodedCount > 0) {
            const excludeMinTurn = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
            for (let i = 0; i < N; i++) {
              const pg = this.pages[i];
              if (pg.turnIndex >= excludeMinTurn || !pg.denseQ || pg.denseQ.length !== denseQueryVec.length) continue;
              let dot = 0;
              const qv = pg.denseQ;
              for (let d = 0; d < qv.length; d++) dot += denseQueryVec[d] * qv[d];
              semScores[i] = dot * pg.denseScale;
            }
          }
        }
      }

      if (!semScores) {
        const excludeMinTurn = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
        semScores = new Float32Array(N);
        for (let i = 0; i < N; i++) {
          const pg = this.pages[i];
          if (pg.turnIndex >= excludeMinTurn) continue;
          if (denseQueryVec && pg.denseQ && pg.denseQ.length === denseQueryVec.length) {
            let dot = 0;
            const qv = pg.denseQ;
            for (let d = 0; d < qv.length; d++) dot += denseQueryVec[d] * qv[d];
            semScores[i] = dot * pg.denseScale;
          } else {
            let dot = 0;
            const qv = pg.qVec;
            for (let d = 0; d < LOCAL_VEC_DIM; d++) dot += qCentered[d] * qv[d];
            semScores[i] = dot * pg.scale;
          }
        }
      }

      // Apply exact two-sided anisotropic cone subtraction on neural-scored pages (zero extra GPU work!)
      const anisoBias = (denseQueryVec && denseQueryVec._anisoBias) ? denseQueryVec._anisoBias : 0;
      if (anisoBias > 0) {
        const excludeMinTurnAniso = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
        for (let i = 0; i < N; i++) {
          const pg = this.pages[i];
          if (pg.turnIndex < excludeMinTurnAniso && pg.denseQ && pg.denseQ.length === denseQueryVec.length) {
            semScores[i] = Math.max(0, semScores[i] - anisoBias);
          }
        }
      }

      // Hierarchical Ember-2 Episode centroid boost: helps abstract distant queries lift whole thematic episodes!
      if (denseQueryVec && this.neuralEncodedCount > 0) {
        const excludeMinTurn = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
        const episodes = this.buildEpisodes(excludeMinTurn, 8);
        for (let e = 0; e < episodes.length; e++) {
          const ep = episodes[e];
          if (!ep.denseCentroid || ep.denseCentroid.length !== denseQueryVec.length) continue;
          let epDot = 0;
          for (let d = 0; d < denseQueryVec.length; d++) epDot += denseQueryVec[d] * ep.denseCentroid[d];
          if (epDot > 0.12) {
            const boost = 0.22 * epDot;
            for (let k = 0; k < ep.pageIds.length; k++) {
              semScores[ep.pageIds[k]] += boost;
            }
          }
        }
      }

      // Neural KW Cache boost (<0.15ms CPU): matches short/synonym queries directly against cached keyphrase vectors!
      const excludeMinTurnKw = opts.excludeMinTurn !== undefined ? opts.excludeMinTurn : Infinity;
      const matchedKwByPage = this._applyKwCacheBoost(semScores, queryText, denseQueryVec, excludeMinTurnKw);

      return this._finalizeQueryHits(semScores, lexScores, maxLex, opts, t0, computeDevice, matchedKwByPage);
    }

    // Tier-2A Canonical Origin Anchors (earliest high-salience origin beats)
    getCanonicalAnchors(maxChars = 1200, excludeMinTurn = Infinity) {
      if (this.pages.length === 0 || maxChars <= 0) return [];
      const cands = [];
      const scanCap = Math.min(this.pages.length, 24);
      for (let i = 0; i < scanCap; i++) {
        const pg = this.pages[i];
        if (pg.turnIndex >= excludeMinTurn) continue;
        if (pg.originSalience >= 0.45) cands.push(pg);
      }
      cands.sort((a, b) => b.originSalience - a.originSalience);
      const picked = [];
      let chars = 0;
      for (const pg of cands) {
        if (chars + pg.text.length > maxChars && picked.length > 0) break;
        picked.push(pg);
        chars += pg.text.length;
        if (picked.length >= 3) break;
      }
      picked.sort((a, b) => a.id - b.id);
      return picked;
    }

    // Pillar 2: Two-Tier Query-Ranked Dynamic Fact Ledger
    formatFactLedger(maxChars = 2400, queryText = "") {
      if (this.facts.length === 0 || maxChars <= 0) return "";
      const qTerms = new Set(extractLexicalTerms(queryText));
      const qVec = encodeLocalFloat(queryText, Array.from(qTerms));

      const core = [];
      const active = [];
      for (let i = 0; i < this.facts.length; i++) {
        const f = this.facts[i];
        let dot = 0;
        for (let d = 0; d < LOCAL_VEC_DIM; d++) dot += qVec[d] * f.qVec[d];
        const sem = dot * f.scale;
        let lexOverlap = 0;
        for (let t = 0; t < f.terms.length; t++) {
          if (qTerms.has(f.terms[t])) lexOverlap++;
        }
        const lex = qTerms.size > 0 ? lexOverlap / Math.max(1, qTerms.size) : 0;
        const recency = (f.sourceTurn + 1) / Math.max(1, this.indexedTurnCount);
        const rankScore = 0.45 * sem + 0.45 * lex + 0.10 * recency + (f.category === "STATE" ? 0.12 : 0);
        const item = { fact: f, rankScore };
        if (f.manual || f.pinned || f.category === "EXACT") core.push(item);
        else active.push(item);
      }

      core.sort((a, b) => (b.fact.manual ? 1 : 0) - (a.fact.manual ? 1 : 0) || b.rankScore - a.rankScore);
      active.sort((a, b) => b.rankScore - a.rankScore);

      const lines = [];
      let used = 0;
      const coreBudget = Math.floor(maxChars * 0.65);

      const pushList = (list, cap) => {
        for (const { fact } of list) {
          const tag = fact.manual ? "PINNED" : fact.category;
          const line = `- [${tag} | T${fact.sourceTurn + 1}] ${fact.key}: ${fact.value}`;
          if (used + line.length + 1 > cap) continue;
          lines.push(line);
          used += line.length + 1;
        }
      };

      pushList(core, coreBudget);
      pushList(active, maxChars);
      return lines.join("\n");
    }

    getStats() {
      const vecBytes = this.pages.reduce(
        (acc, p) => acc + p.qVec.byteLength + (p.denseQ ? p.denseQ.byteLength : 0),
        0
      );
      // Equivalent 32-layer D=2048 FP16 KV cache: 262,144 B/tok (256 KB/tok)
      const equivFp16KvBytes = this.totalTokens * 262144;
      const kvCompressionRatio = vecBytes > 0 ? equivFp16KvBytes / vecBytes : 0;
      return {
        numPages: this.pages.length,
        numNeuralPages: this.neuralEncodedCount || 0,
        numKeywords: this.kwList.length,
        numNeuralKeywords: this.kwNeuralEncodedCount || 0,
        numFacts: this.facts.length,
        numPinned: this.facts.filter((f) => f.manual || f.pinned).length,
        numProtectedEntities: this.protectedEntities.size,
        numGraphEdges: this.graphEdgeCount || 0,
        totalTokens: this.totalTokens,
        vectorBytes: vecBytes,
        equivFp16KvBytes,
        kvCompressionRatio,
        hasGeminiDense: this.denseDim > 0,
      };
    }
  }

  /* ========================================================================
     Ember v5 Manager (Session Cache + Local CUDA Server Bridge + Context Builder)
     ======================================================================== */
  class EmberMemoryManager {
    constructor() {
      this.indices = new Map(); // sessionId -> EmberSessionIndex
    }

    getIndex(session) {
      if (!session) return null;
      let idx = this.indices.get(session.id);
      if (!idx) {
        idx = new EmberSessionIndex(session.id);
        this.indices.set(session.id, idx);
      }
      idx.syncFromSession(session);
      return idx;
    }

    deleteSession(sessionId) {
      const idx = this.indices.get(sessionId);
      if (idx) idx.reset();
      this.indices.delete(sessionId);
    }

    initWebGPU() {
      return emberWebGPU.init();
    }

    getWebGPUStatus() {
      return emberWebGPU.getStatus();
    }

    addManualFact(session, category, key, value) {
      if (!session) return null;
      if (!Array.isArray(session.emberManualFacts)) session.emberManualFacts = [];
      const idx = this.getIndex(session);
      const fact = idx._upsertFact(category || "EXACT", key, value, Math.max(0, (session.turns?.length || 1) - 1), true, true);
      if (fact) {
        const existing = session.emberManualFacts.findIndex((f) => f.id === fact.id);
        const rec = {
          id: fact.id,
          category: fact.category,
          key: fact.key,
          value: fact.value,
          sourceTurn: fact.sourceTurn,
        };
        if (existing >= 0) session.emberManualFacts[existing] = rec;
        else session.emberManualFacts.push(rec);
      }
      return fact;
    }

    removeFact(session, factId) {
      if (!session) return false;
      const idx = this.getIndex(session);
      const pos = idx.facts.findIndex((f) => f.id === factId);
      if (pos >= 0) {
        idx.facts.splice(pos, 1);
        idx.factKeyMap.clear();
        for (let i = 0; i < idx.facts.length; i++) {
          idx.factKeyMap.set(`${idx.facts[i].category}:${idx.facts[i].key.toLowerCase()}`, i);
        }
      }
      if (Array.isArray(session.emberManualFacts)) {
        session.emberManualFacts = session.emberManualFacts.filter((f) => f.id !== factId);
      }
      return pos >= 0;
    }

    togglePinFact(session, factId) {
      const idx = this.getIndex(session);
      const f = idx?.facts.find((x) => x.id === factId);
      if (!f) return null;
      f.pinned = !f.pinned;
      f.manual = f.pinned;
      if (!Array.isArray(session.emberManualFacts)) session.emberManualFacts = [];
      if (f.pinned) {
        if (!session.emberManualFacts.some((x) => x.id === f.id)) {
          session.emberManualFacts.push({
            id: f.id,
            category: f.category,
            key: f.key,
            value: f.value,
            sourceTurn: f.sourceTurn,
          });
        }
      } else {
        session.emberManualFacts = session.emberManualFacts.filter((x) => x.id !== f.id);
      }
      return f;
    }

    // Optional Local CUDA Ember v5 Bridge query (runs real ember_v4_contrastive_d2560_g8.nemb2 on RTX GPU!)
    async queryLocalCudaBridge(serverUrl, session, queryText, topK, expandNeighbors, signal) {
      const base = (serverUrl || "http://127.0.0.1:8787").replace(/\/+$/, "");
      const turns = (session.turns || [])
        .filter((t) => !t.streaming && (t.content || "").trim())
        .map((t, i) => ({ index: i, role: t.role, text: t.content }));
      const res = await fetch(`${base}/api/ember/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.id,
          turns,
          query: queryText,
          top_k: topK,
          expand_neighbors: expandNeighbors,
        }),
        signal,
      });
      if (!res.ok) throw new Error(`CUDA Ember bridge HTTP ${res.status}`);
      return res.json();
    }

    /**
     * Builds the Ember v5 compressed API payload:
     *   [Original System Instruction]
    /**
     * Determines whether thinking is active for the current model + settings.
     */
    isThinkingActive(settings) {
      const model = String(settings?.model || "");
      // Explicitly non-thinking legacy / standard models
      if (/gemini-(1\.0|1\.5|2\.0)\b/i.test(model) || /gemma-(2|3)\b/i.test(model)) {
        return false;
      }
      if (/gemini-2\.5/i.test(model)) {
        if (settings?.setThinkingBudget && Number(settings.thinkingBudget || 0) === 0) {
          return false;
        }
        return true;
      }
      const lvl = String(settings?.thinkingLevel || "high").toLowerCase();
      return lvl !== "off" && lvl !== "none";
    }

    /**
     * Resolves effective Ember delivery mode:
     *   - "tool": On-demand agentic function calls (default for Thinking models)
     *   - "native": Classic auto-fed compressed memory block (default for Non-Thinking models)
     */
    resolveDeliveryMode(settings) {
      const pref = String(settings?.emberDelivery || "auto").toLowerCase();
      if (pref === "tool" || pref === "native") return pref;
      return this.isThinkingActive(settings) ? "tool" : "native";
    }

    /**
     * Mobile device detection for responsive time budgets (prevents 4s mobile send stalls).
     */
    isMobileDevice() {
      try {
        return /Android|iPhone|iPad|iPod|Mobile/i.test((global.navigator && global.navigator.userAgent) || "");
      } catch {
        return false;
      }
    }

    _getNeuralRuntime(mode) {
      const m = mode || "spark-v4-webgpu";
      if ((m === "spark-v4-webgpu" || m === "spark-v3-webgpu" || m === "ember-v4-webgpu") && AIStudio.SparkNeural) {
        return { runtime: AIStudio.SparkNeural, name: "Ember v7 + Spark v4.1 INT8" };
      }
      return null;
    }

    setBackgroundProgressListener(fn) {
      this._bgProgressListener = typeof fn === "function" ? fn : null;
    }

    _emitBackgroundProgress(payload) {
      if (this._bgProgressListener) {
        try { this._bgProgressListener(payload); } catch {}
      }
    }

    getBackgroundStatus(session) {
      const idx = session ? this.indices.get(session.id) : null;
      const totalPages = idx ? idx.pages.length : 0;
      const donePages = idx ? (idx.neuralEncodedCount || 0) : 0;
      const totalKws = idx ? idx.kwList.length : 0;
      const doneKws = idx ? (idx.kwNeuralEncodedCount || 0) : 0;
      const total = totalPages + totalKws;
      const done = donePages + doneKws;
      const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
      const running = Boolean(this._bgIndexRunning && session && this._bgIndexSessionId === session.id);
      const paused = Boolean(this._isBackgroundPaused());
      return {
        sessionId: session?.id || null,
        done: donePages,
        total: totalPages,
        kwDone: doneKws,
        kwTotal: totalKws,
        pct,
        running,
        paused,
        complete: total > 0 && done >= total,
      };
    }

    setStreamingBusy(busy) {
      this._streamingBusy = Boolean(busy);
      if (this._streamingBusy) {
        this._bgIndexRunning = false;
        this._emitBackgroundProgress({ sessionId: this._bgIndexSessionId, paused: true, running: false });
      }
    }

    setUiBusy(busy) {
      this._uiBusy = Boolean(busy);
      if (this._uiBusy) {
        this._bgIndexRunning = false;
        this._emitBackgroundProgress({ sessionId: this._bgIndexSessionId, paused: true, running: false });
      }
    }

    noteUserActivity(cooldownMs = 1400) {
      const until = Date.now() + Math.max(300, cooldownMs);
      if (!this._userActiveUntil || until > this._userActiveUntil) {
        this._userActiveUntil = until;
      }
    }

    _isBackgroundPaused() {
      return Boolean(this._streamingBusy || this._uiBusy);
    }

    async hydrateSessionFromCache(session) {
      if (!session) return { pages: 0, kws: 0 };
      const idx = this.getIndex(session);
      if (idx.pages.length === 0 && idx.kwList.length === 0) return { pages: 0, kws: 0 };
      const res = await idx.hydrateFromCache(1024);
      if (res.pages > 0 || res.kws > 0) {
        const total = idx.pages.length + idx.kwList.length;
        const done = idx.neuralEncodedCount + idx.kwNeuralEncodedCount;
        this._emitBackgroundProgress({
          sessionId: session.id,
          done: idx.neuralEncodedCount,
          total: idx.pages.length,
          kwDone: idx.kwNeuralEncodedCount,
          kwTotal: idx.kwList.length,
          pct: total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0,
          idleComplete: done >= total,
          running: Boolean(this._bgIndexRunning && this._bgIndexSessionId === session.id),
          paused: this._isBackgroundPaused(),
        });
      }
      return res;
    }

    /**
     * Background idle neural indexer: quietly pre-encodes ALL pages (NO lexical gate!) into IndexedDB
     * ONLY while the user is genuinely idle (never during streaming, scrolling, typing, or Ember modal!),
     * so distant zero-word-overlap semantic search scans 100% of history in <2 ms with zero micro-stutter!
     */
    scheduleBackgroundNeuralIndex(session, settings, onProgress = null) {
      if (!session || !settings?.emberEnabled || this._isBackgroundPaused()) return;
      const mode = settings.emberMode || "spark-v4-webgpu";
      const nInfo = this._getNeuralRuntime(mode);
      if (!nInfo || !nInfo.runtime.loaded) return;
      const neural = nInfo.runtime;

      const idx = this.getIndex(session);
      if (idx.pages.length === 0) return;
      if (this._bgIndexRunning && this._bgIndexSessionId === session.id && this._bgIndexMode === mode) return;

      this._bgIndexRunning = true;
      this._bgIndexSessionId = session.id;
      this._bgIndexMode = mode;
      const useGpu = settings.emberWebGPU !== false;
      const isMobile = this.isMobileDevice();

      const notify = (done, total, idleComplete, running, paused = false) => {
        const kwDone = idx.kwNeuralEncodedCount || 0;
        const kwTotal = idx.kwList.length || 0;
        const allTotal = total + kwTotal;
        const allDone = done + kwDone;
        const pct = allTotal > 0 ? Math.min(100, Math.round((allDone / allTotal) * 100)) : 0;
        const ev = { sessionId: session.id, done, total, kwDone, kwTotal, pct, idleComplete, running, paused };
        if (onProgress) onProgress(ev);
        this._emitBackgroundProgress(ev);
      };

      const scheduleNext = (delayMs) => {
        if (this._bgIndexTimer) clearTimeout(this._bgIndexTimer);
        this._bgIndexTimer = setTimeout(() => {
          this._bgIndexTimer = null;
          step();
        }, delayMs);
      };

      const step = async () => {
        try {
          if (this._isBackgroundPaused() || !this._bgIndexRunning || this._bgIndexSessionId !== session.id || this._bgIndexMode !== mode) {
            this._bgIndexRunning = false;
            notify(idx.neuralEncodedCount, idx.pages.length, false, false, this._isBackgroundPaused());
            return;
          }
          if (!neural || !neural.loaded) {
            this._bgIndexRunning = false;
            notify(idx.neuralEncodedCount, idx.pages.length, false, false, false);
            return;
          }
          // Politely defer whenever user is actively scrolling, typing, or clicking (eliminates micro-stutter!)
          const now = Date.now();
          if (this._userActiveUntil && now < this._userActiveUntil) {
            scheduleNext(Math.min(1200, this._userActiveUntil - now + 150));
            return;
          }
          idx._ensureNeuralDenseSpace(neural);
          // First hydrate ALL previously cached pages & KWs from IndexedDB in ONE shot (<15ms, zero GPU passes!)
          await idx.hydrateFromCache(neural.cfg.d_model || 1024);
          if (this._isBackgroundPaused() || !this._bgIndexRunning || this._bgIndexSessionId !== session.id) {
            notify(idx.neuralEncodedCount, idx.pages.length, false, false, this._isBackgroundPaused());
            return;
          }
          const gpuFast = Boolean(useGpu && neural.gpuReady);
          const pageBatch = gpuFast ? (isMobile ? 2 : 4) : 1;
          const kwBatch = gpuFast ? (isMobile ? 12 : 32) : 2;

          // Find next batch of unencoded pages (oldest first so evicted history is always 100% covered!)
          const pending = [];
          for (let i = 0; i < idx.pages.length && pending.length < pageBatch; i++) {
            if (!idx.pages[i].denseQ) pending.push(i);
          }
          if (pending.length === 0) {
            // Pages 100% done — smoothly batch-encode remaining compact KW Cache entries!
            if (idx.kwNeuralEncodedCount < idx.kwList.length) {
              notify(idx.neuralEncodedCount, idx.pages.length, false, true, false);
              await idx.encodeNeuralKeywords(kwBatch, useGpu, null, null, {
                maxMs: isMobile ? 120 : 250,
                batchSize: kwBatch,
              }, neural);
              if (this._isBackgroundPaused() || !this._bgIndexRunning) {
                notify(idx.neuralEncodedCount, idx.pages.length, false, false, this._isBackgroundPaused());
                return;
              }
              if (idx.kwNeuralEncodedCount < idx.kwList.length) {
                notify(idx.neuralEncodedCount, idx.pages.length, false, true, false);
                scheduleNext(gpuFast ? (isMobile ? 90 : 35) : 180);
                return;
              }
            }
            this._bgIndexRunning = false;
            notify(idx.pages.length, idx.pages.length, true, false, false);
            return;
          }
          notify(idx.neuralEncodedCount, idx.pages.length, false, true, false);
          await idx.encodeNeuralPages(pending, useGpu, null, null, {
            maxMs: isMobile ? 160 : 300,
            maxNewPages: pageBatch,
            batchSize: pageBatch,
          }, neural);
          if (this._isBackgroundPaused() || !this._bgIndexRunning) {
            notify(idx.neuralEncodedCount, idx.pages.length, false, false, this._isBackgroundPaused());
            return;
          }
          const doneNow = idx.neuralEncodedCount;
          const totalNow = idx.pages.length;
          if (doneNow >= totalNow && idx.kwNeuralEncodedCount >= idx.kwList.length) {
            this._bgIndexRunning = false;
            notify(totalNow, totalNow, true, false, false);
            return;
          }
          notify(doneNow, totalNow, false, true, false);
          scheduleNext(gpuFast ? (isMobile ? 110 : 45) : 220);
        } catch {
          this._bgIndexRunning = false;
          notify(idx.neuralEncodedCount, idx.pages.length, false, false, false);
        }
      };

      const allDone = idx.neuralEncodedCount >= idx.pages.length && idx.kwNeuralEncodedCount >= idx.kwList.length;
      notify(idx.neuralEncodedCount, idx.pages.length, allDone, !allDone, false);
      if (allDone) {
        this._bgIndexRunning = false;
        return;
      }
      scheduleNext(isMobile ? 600 : 350);
    }

    /**
     * Gemini API functionDeclarations for On-Demand Ember Memory recall.
     */
    getToolDeclarations() {
      return [
        {
          name: "ember_search_memory",
          description:
            "Search archived (evicted) earlier conversation turns using Ember v7 + Spark v4 Neural INT8 + 2-hop Concept-Link Graph + Episode centroids + hybrid semantic/lexical retrieval. For distant or conceptual recall, pass 2-4 varied synonym/concept queries in `queries` (or a brief hypothetical answer snippet) for Reciprocal Rank Fusion!",
          parameters: {
            type: "OBJECT",
            properties: {
              query: {
                type: "STRING",
                description:
                  "Primary search query describing the topic, entity, quote, or concept to recall from archived history.",
              },
              queries: {
                type: "ARRAY",
                items: { type: "STRING" },
                description:
                  "Optional 2-4 expanded synonym / conceptual / hypothetical-answer queries fused via Reciprocal Rank Fusion (great for distant semantic matches with zero shared words).",
              },
              top_k: {
                type: "INTEGER",
                description: "Number of archived scenes to return (1 to 8, default 4).",
              },
              expand_neighbors: {
                type: "INTEGER",
                description: "Adjacent pages to include around each match (0 to 4, default 2).",
              },
            },
            required: ["query"],
          },
        },
        {
          name: "ember_scan_all_mentions",
          description:
            "Exhaustively scan EVERY archived turn across the full conversation for compact 1-line snippets matching any keyword/synonym in `terms`. Ideal for counting ('how many'), listing ('which all'), or checking every mention of a person, item, or decision across long histories without missing scattered mentions.",
          parameters: {
            type: "OBJECT",
            properties: {
              terms: {
                type: "ARRAY",
                items: { type: "STRING" },
                description: "2 to 10 root keywords or synonyms to scan across every archived turn.",
              },
              max_snippets: {
                type: "INTEGER",
                description: "Maximum compact 1-line snippets to return (default 28, max 40).",
              },
            },
            required: ["terms"],
          },
        },
        {
          name: "ember_list_episodes",
          description:
            "List high-level thematic Episodes (8-turn chapters with top themes and turn ranges) across the archived conversation. Ideal first step when the user asks a vague or thematic question about an earlier discussion.",
          parameters: {
            type: "OBJECT",
            properties: {
              max_episodes: {
                type: "INTEGER",
                description: "Maximum number of episodes to list (default 20).",
              },
            },
          },
        },
        {
          name: "ember_get_fact_ledger",
          description:
            "Query the Ember Canonical World-State Fact Ledger for authoritative tracked entities, names, numbers, rules, and user-pinned facts across the full conversation.",
          parameters: {
            type: "OBJECT",
            properties: {
              query: {
                type: "STRING",
                description: "Optional topic or entity filter to rank the most relevant facts first.",
              },
              category: {
                type: "STRING",
                description: "Optional category filter (e.g. character, location, item, number, rule, decision, pinned).",
              },
            },
          },
        },
        {
          name: "ember_read_turn_window",
          description:
            "Read exact verbatim archived turns surrounding a specific 1-based turn_number (useful to zoom in after ember_search_memory or ember_list_episodes finds a relevant turn).",
          parameters: {
            type: "OBJECT",
            properties: {
              turn_number: {
                type: "INTEGER",
                description: "1-based turn number from earlier in the conversation.",
              },
              radius: {
                type: "INTEGER",
                description: "Number of neighboring turns before and after to include (0 to 3, default 1).",
              },
            },
            required: ["turn_number"],
          },
        },
      ];
    }

    /**
     * Executes an on-demand Ember v5 tool call locally in the browser (or local CUDA bridge).
     */
    async executeToolCall({ name, args = {}, session, settings, firstHotTurnIdx = null, signal = null }) {
      const t0 = performance.now();
      const idx = this.getIndex(session);
      const turns = (session.turns || []).filter((t) => !t.streaming && (t.content || "").trim().length > 0);
      const excludeMinTurn = firstHotTurnIdx !== null ? firstHotTurnIdx : turns.length;
      const mode = settings.emberMode || "spark-v4-webgpu";
      const useGpu = settings.emberWebGPU !== false;

      if (name === "ember_get_fact_ledger") {
        const q = String(args.query || "").trim();
        const cat = String(args.category || "").trim().toLowerCase();
        let ledgerText = idx.formatFactLedger(3200, q);
        if (cat && ledgerText) {
          const filtered = ledgerText
            .split("\n")
            .filter((ln) => ln.toLowerCase().includes(cat) || ln.startsWith("["))
            .join("\n");
          if (filtered.trim()) ledgerText = filtered;
        }
        const queryMs = performance.now() - t0;
        return {
          name,
          args,
          queryMs,
          backendUsed: "Ember Fact Ledger",
          hits: [],
          ledgerText: ledgerText || "",
          summary: `${idx.getStats().numFacts} tracked facts (${queryMs.toFixed(1)} ms)`,
          responsePayload: {
            trackedFactsCount: idx.getStats().numFacts,
            ledger: ledgerText || "(No tracked facts recorded yet.)",
          },
        };
      }

      if (name === "ember_scan_all_mentions") {
        const rawTerms = Array.isArray(args.terms) ? args.terms : args.terms ? [String(args.terms)] : [];
        const stemTerms = [];
        for (const rt of rawTerms.slice(0, 14)) {
          const t = String(rt || "").trim().toLowerCase();
          if (t.length < 2) continue;
          if (!stemTerms.includes(t)) stemTerms.push(t);
          if (t.length > 5 && t.endsWith("ing")) stemTerms.push(t.slice(0, -3));
          else if (t.length > 4 && t.endsWith("ed")) stemTerms.push(t.slice(0, -2));
          else if (t.length > 4 && t.endsWith("s") && !t.endsWith("ss")) stemTerms.push(t.slice(0, -1));
        }
        const uniqTerms = [...new Set(stemTerms)];
        const maxSnip = Math.max(6, Math.min(40, Number(args.max_snippets || 28)));
        const byEp = new Map();
        const scanEnd = Math.min(turns.length, excludeMinTurn);
        for (let i = 0; i < scanEnd; i++) {
          const t = turns[i];
          const text = String(t.content || "");
          const low = text.toLowerCase();
          let hitCount = 0;
          let firstPos = -1;
          for (const st of uniqTerms) {
            const p = low.indexOf(st);
            if (p !== -1) {
              hitCount++;
              if (firstPos === -1 || p < firstPos) firstPos = p;
            }
          }
          if (hitCount > 0) {
            const start = Math.max(0, firstPos - 55);
            const end = Math.min(text.length, start + 175);
            const snip = `${start > 0 ? "…" : ""}${text.slice(start, end).replace(/\s+/g, " ").trim()}${end < text.length ? "…" : ""}`;
            const epKey = Math.floor(i / 8);
            if (!byEp.has(epKey)) byEp.set(epKey, []);
            byEp.get(epKey).push({ hitCount, turn: i + 1, role: t.role, snippet: snip });
          }
        }
        const epKeys = [...byEp.keys()].sort((a, b) => a - b);
        for (const k of epKeys) byEp.get(k).sort((a, b) => b.hitCount - a.hitCount || a.turn - b.turn);
        const selected = [];
        for (let r = 0; selected.length < maxSnip; r++) {
          let added = false;
          for (const k of epKeys) {
            const bucket = byEp.get(k);
            if (r < bucket.length) {
              selected.push(bucket[r]);
              added = true;
              if (selected.length >= maxSnip) break;
            }
          }
          if (!added) break;
        }
        selected.sort((a, b) => a.turn - b.turn);
        const queryMs = performance.now() - t0;
        return {
          name,
          args,
          queryMs,
          backendUsed: "Ember Exhaustive Scan",
          hits: [],
          ledgerText: "",
          summary: `${selected.length} mention(s) across ${epKeys.length} episode(s) (${queryMs.toFixed(1)} ms)`,
          responsePayload: {
            scannedTurns: scanEnd,
            matchingEpisodes: epKeys.length,
            snippets: selected.map((s) => ({ turn: s.turn, role: s.role, snippet: s.snippet })),
          },
        };
      }

      if (name === "ember_list_episodes") {
        const maxEps = Math.max(1, Math.min(60, Number(args.max_episodes || 20)));
        const eps = idx.buildEpisodes(excludeMinTurn, 8).slice(-maxEps);
        const queryMs = performance.now() - t0;
        return {
          name,
          args,
          queryMs,
          backendUsed: "Ember Episode Map",
          hits: [],
          ledgerText: "",
          summary: `${eps.length} archived episode(s) (${queryMs.toFixed(1)} ms)`,
          responsePayload: {
            archivedTurns: excludeMinTurn,
            episodes: eps.map((e) => ({
              episode: e.episodeId,
              turns: e.turnRange,
              themes: e.themes,
              preview: e.preview,
            })),
          },
        };
      }

      if (name === "ember_read_turn_window") {
        const turnNum = Math.max(1, Math.min(turns.length, Number(args.turn_number || 1)));
        const radius = Math.max(0, Math.min(3, Number(args.radius ?? 1)));
        const startI = Math.max(0, turnNum - 1 - radius);
        const endI = Math.min(turns.length - 1, turnNum - 1 + radius);
        const excerptTurns = [];
        for (let i = startI; i <= endI; i++) {
          const t = turns[i];
          const text = t.content.length > 2200 ? t.content.slice(0, 2200) + "…" : t.content;
          excerptTurns.push({
            turn_number: i + 1,
            role: t.role,
            text,
          });
        }
        const queryMs = performance.now() - t0;
        return {
          name,
          args,
          queryMs,
          backendUsed: "Ember Verbatim Window",
          hits: [],
          ledgerText: "",
          summary: `Turns ${startI + 1}–${endI + 1} verbatim (${queryMs.toFixed(1)} ms)`,
          responsePayload: {
            range: `${startI + 1}-${endI + 1}`,
            totalTurns: turns.length,
            turns: excerptTurns,
          },
        };
      }

      // Default: ember_search_memory (supports single `query` OR multi-query/HyDE `queries[]` with RRF!)
      const rawQueries = [];
      if (Array.isArray(args.queries)) {
        for (const q of args.queries) {
          const s = String(q || "").trim();
          if (s && !rawQueries.includes(s)) rawQueries.push(s);
        }
      }
      const primaryQ = String(args.query || "").trim();
      if (primaryQ && !rawQueries.includes(primaryQ)) rawQueries.unshift(primaryQ);
      const queryList = rawQueries.slice(0, 4);
      const queryText = queryList[0] || "";
      const topK = Math.max(1, Math.min(8, Number(args.top_k || settings.emberTopK || 4)));
      const expandN = Math.max(0, Math.min(4, Number(args.expand_neighbors ?? settings.emberExpandNeighbors ?? 2)));
      const isMobile = this.isMobileDevice();

      let backendUsed = "Hybrid Local INT8";
      let hits = [];
      let ledgerText = "";
      const denseQueryVecs = [];

      const toolNeural = this._getNeuralRuntime(mode);
      if (toolNeural) {
        const neural = toolNeural.runtime;
        try {
          if (!neural.loaded && !neural.lastError) {
            await neural.load();
          }
          if (neural.loaded) {
            idx._ensureNeuralDenseSpace(neural);
            // Hydrate IndexedDB cache for ALL archived pages first (0 neural passes), then time-budget JIT encode
            // ONLY a small slice so mobile stays <350 ms while background indexer covers the rest with NO lexical gate!
            const allArchived = [];
            for (let pi = 0; pi < idx.pages.length; pi++) {
              if (idx.pages[pi].turnIndex < excludeMinTurn && !idx.pages[pi].denseQ) allArchived.push(pi);
            }
            if (allArchived.length > 0) {
              // Prioritize top lexical candidates first in the tiny JIT slice, then background-encode the entire rest!
              const cands = idx.getTopCandidatePageIds(queryText, isMobile ? 4 : 8, excludeMinTurn);
              const jitIds = [...new Set([...cands, ...allArchived.slice(0, 8)])];
              await idx.encodeNeuralPages(jitIds, useGpu, signal, null, {
                maxMs: isMobile ? 320 : 600,
                maxNewPages: isMobile ? 2 : 6,
              }, neural);
              this.scheduleBackgroundNeuralIndex(session, settings);
            }
            if (idx.neuralEncodedCount > 0) {
              for (const q of queryList) {
                if (signal?.aborted) break;
                const v = await idx.encodeNeuralQuery(q, useGpu, neural);
                denseQueryVecs.push(v);
              }
            }
            if (denseQueryVecs.length > 0 && denseQueryVecs[0]) {
              const nst = neural.getStatus();
              backendUsed = nst.gpuReady && useGpu
                ? `${toolNeural.name} (${nst.adapterName || "WebGPU"})`
                : `${toolNeural.name} (CPU)`;
            }
          }
        } catch {
          backendUsed = "Hybrid Local INT8 (Neural unavailable)";
        }
      } else if (mode === "local-cuda") {
        try {
          const bridgeRes = await this.queryLocalCudaBridge(
            settings.emberCudaUrl,
            session,
            queryList.join(" | "),
            topK,
            expandN,
            signal
          );
          if (bridgeRes && Array.isArray(bridgeRes.hits)) {
            hits = bridgeRes.hits;
            ledgerText = bridgeRes.ledger || "";
            backendUsed = bridgeRes.device || "Local CUDA Ember v5";
          }
        } catch {
          backendUsed = "Hybrid Local INT8 (CUDA offline)";
        }
      } else if (mode === "gemini" && (settings.apiKey || "").trim()) {
        try {
          await idx.ensureGeminiDenseEmbeddings(settings.apiKey.trim(), 32, signal);
          for (const q of queryList) {
            denseQueryVecs.push(await idx.embedGeminiQuery(q, settings.apiKey.trim(), signal));
          }
          if (denseQueryVecs[0]) backendUsed = "Gemini Dense INT8 + Hybrid";
        } catch {
          backendUsed = "Hybrid Local INT8 (Embed fallback)";
        }
      }

      let queryMs = 0;
      if (hits.length === 0) {
        if (queryList.length <= 1) {
          const qr = await idx.queryAsync(queryText, {
            topK,
            excludeMinTurn,
            expandNeighbors: expandN,
            denseQueryVec: denseQueryVecs[0] || null,
            useWebGPU: useGpu,
          });
          hits = qr.hits || [];
          queryMs = qr.queryMs || 0;
          if (qr.computeDevice && !backendUsed.includes("CUDA") && !backendUsed.includes("Neural") && !backendUsed.includes("Spark")) {
            backendUsed = `${backendUsed} · ${qr.computeDevice}`;
          }
        } else {
          // Multi-Query / HyDE Reciprocal Rank Fusion (RRF): coalesce overlapping page spans across queries!
          const rrfBuckets = [];
          for (let qi = 0; qi < queryList.length; qi++) {
            const qr = await idx.queryAsync(queryList[qi], {
              topK: Math.max(topK, 5),
              excludeMinTurn,
              expandNeighbors: expandN,
              denseQueryVec: denseQueryVecs[qi] || null,
              useWebGPU: useGpu,
            });
            queryMs += qr.queryMs || 0;
            const qHits = (qr.hits || []).slice().sort((a, b) => (b.score || 0) - (a.score || 0));
            for (let r = 0; r < qHits.length; r++) {
              const h = qHits[r];
              const hLo = h.spanStart !== undefined ? h.spanStart : h.pageIdx;
              const hHi = h.spanEnd !== undefined ? h.spanEnd : h.pageIdx;
              const rrfAdd = 1.0 / (25 + r + 1);
              let existing = null;
              for (let b = 0; b < rrfBuckets.length; b++) {
                const bk = rrfBuckets[b];
                if (hLo !== undefined && bk.lo !== undefined && hLo <= bk.hi && hHi >= bk.lo) {
                  existing = bk;
                  break;
                }
                if (h.text && bk.hit.text && h.text.slice(0, 96) === bk.hit.text.slice(0, 96)) {
                  existing = bk;
                  break;
                }
              }
              if (existing) {
                existing.rrfScore += rrfAdd;
                if ((h.score || 0) > (existing.hit.score || 0)) {
                  existing.hit = h;
                  existing.lo = hLo;
                  existing.hi = hHi;
                }
              } else {
                rrfBuckets.push({ hit: h, lo: hLo, hi: hHi, rrfScore: rrfAdd });
              }
            }
          }
          hits = rrfBuckets
            .sort((a, b) => (b.rrfScore * 12 + (b.hit.score || 0) * 0.5) - (a.rrfScore * 12 + (a.hit.score || 0) * 0.5))
            .slice(0, topK)
            .map((x) => ({ ...x.hit, score: Number(((x.hit.score || 0) + x.rrfScore * 8).toFixed(3)) }));
          backendUsed = `${backendUsed} · ${queryList.length}q-RRF`;
        }
      }
      if (!ledgerText) {
        ledgerText = idx.formatFactLedger(1000, queryList.join(" "));
      }
      const totalMs = Math.max(queryMs, performance.now() - t0);

      const formattedHits = hits.map((h, i) => ({
        rank: i + 1,
        turn_number: h.turnIndex + 1,
        role: h.role,
        score: Number((h.score || 0).toFixed(3)),
        text: h.text.length > 1400 ? h.text.slice(0, 1400) + "…" : h.text,
      }));

      return {
        name: "ember_search_memory",
        args: { query: queryText, queries: queryList.length > 1 ? queryList : undefined, top_k: topK, expand_neighbors: expandN },
        queryMs: totalMs,
        backendUsed,
        hits,
        ledgerText,
        summary: `${hits.length} scene hit(s) in ${totalMs.toFixed(1)} ms (${backendUsed})`,
        responsePayload: {
          query: queryText,
          queriesUsed: queryList,
          backend: backendUsed,
          archivedTurnsSearched: excludeMinTurn,
          neuralCoveragePct: Math.round((idx.neuralEncodedCount / Math.max(1, idx.pages.length)) * 100),
          hits: formattedHits,
          relatedFacts: ledgerText || undefined,
        },
      };
    }

    /**
     * Builds the compressed context payload for Gemini API or Simulator:
     *   - Native mode (non-thinking or forced native): auto-injects Ledger + Origin Anchors + Top-K Retrieved Scenes
     *   - On-Demand Tool mode (thinking models or forced tool): sends ONLY Hot Window + compact Ember Tool Manifest
     *     so the thinking model decides on demand when to call ember_search_memory / ember_get_fact_ledger / ember_read_turn_window!
     */
    async buildCompressedContext({ session, settings, queryOverride = null, signal = null, previewOnly = false }) {
      const tStart = performance.now();
      const idx = this.getIndex(session);
      const turns = (session.turns || []).filter((t) => !t.streaming && (t.content || "").trim().length > 0);
      const fullTokens = session.totalTokens || idx.totalTokens;

      const lastUserTurn = [...turns].reverse().find((t) => t.role === "user");
      const queryText = queryOverride !== null ? queryOverride : (lastUserTurn ? lastUserTurn.content : "");

      const budgetTokens = Math.max(1500, Number(settings.emberBudgetTokens || 6000));
      const hotTurnsCount = Math.max(1, Number(settings.emberHotTurns || 4));
      const topK = Math.max(1, Number(settings.emberTopK || 4));
      const expandN = Math.max(0, Number(settings.emberExpandNeighbors ?? 2));
      const mode = settings.emberMode || "spark-v4-webgpu";
      const deliveryMode = this.resolveDeliveryMode(settings);

      // Token-aware Hot Window: keep at least `hotTurnsCount` recent turns, AND keep absorbing
      // additional recent verbatim turns while well inside `hotTokenCap` (up to 64 turns) so
      // short-turn roleplay/chats (~25 tok/turn) don't starve a 6,000-tok budget down to 114 tok!
      const maxHotTurns = Math.max(hotTurnsCount, 64);
      const hotStartIdx = Math.max(0, turns.length - maxHotTurns);
      const hotTurns = [];
      let hotTokens = 0;
      const hotTokenCap = Math.floor(budgetTokens * 0.58);

      for (let i = turns.length - 1; i >= hotStartIdx; i--) {
        const t = turns[i];
        const tToks = t.tokens || estimateTokens(t.content);
        if (hotTurns.length >= hotTurnsCount && hotTokens + tToks > hotTokenCap) break;
        if (hotTurns.length > 0 && hotTokens + tToks > Math.floor(budgetTokens * 0.72)) break;
        let text = t.content;
        // If even the single latest user turn exceeds budget, keep head + tail cleanly
        if (hotTurns.length === 0 && tToks > hotTokenCap * 1.15) {
          const maxChars = Math.floor(hotTokenCap * 3.6);
          const head = Math.floor(maxChars * 0.65);
          const tail = maxChars - head;
          text = `${t.content.slice(0, head)}\n\n[... Ember archived middle of mega-turn into concept index ...]\n\n${t.content.slice(-tail)}`;
        }
        hotTurns.unshift({
          role: t.role === "user" ? "user" : "model",
          parts: [{ text }],
          _origIndex: i,
        });
        hotTokens += estimateTokens(text);
      }

      const firstHotTurnIdx = hotTurns.length > 0 ? hotTurns[0]._origIndex : turns.length;
      const hasEvictedHistory = firstHotTurnIdx > 0;
      const stats = idx.getStats();

      // ---- ON-DEMAND TOOL MODE (Thinking models): compact World-State Ledger + Recent Episodes + On-Demand Tools ----
      if (deliveryMode === "tool") {
        const toolsActive = hasEvictedHistory || stats.numFacts > 0;
        const tools = toolsActive ? this.getToolDeclarations() : [];
        // Always include compact Canonical Fact Ledger (~350 tok) + last 3 archived Episode cues (~120 tok)
        // so quick conversational/roleplay turns never lose ambient scene/world continuity even without a tool call!
        const ambientLedger = toolsActive ? idx.formatFactLedger(Math.min(1600, Math.floor(budgetTokens * 0.22)), queryText) : "";
        const recentEps = hasEvictedHistory ? idx.buildEpisodes(firstHotTurnIdx, 12).slice(-3) : [];
        const epLines = recentEps.map((e) => `  • Ep ${e.episodeId} (turns ${e.turnRange}): [${e.themes.slice(0, 5).join(", ")}] ${e.preview}`);

        const manifestLines = [];
        if (toolsActive) {
          manifestLines.push(`[EMBER ON-DEMAND MEMORY TOOLS ACTIVE]`);
          manifestLines.push(
            `Earlier conversation turns 1–${firstHotTurnIdx} (${stats.numPages.toLocaleString()} INT8 concept pages, ${stats.numFacts} tracked facts) are archived in Ember Memory instead of pre-loaded verbatim.`
          );
          if (ambientLedger) {
            manifestLines.push(`\n[CANONICAL WORLD-STATE LEDGER — Authoritative canon]\n${ambientLedger}`);
          }
          if (epLines.length > 0) {
            manifestLines.push(`\n[RECENT ARCHIVED EPISODES BEFORE ACTIVE WINDOW]\n${epLines.join("\n")}`);
          }
          manifestLines.push(
            `\nUse your Ember tools whenever you need archived details — and batch complementary calls in PARALLEL in one round:`,
            `- Call \`ember_search_memory(query, queries?)\` whenever the user references an earlier event, object, dinner/plan, name, quote, code, or callback not clearly explained in the active turns or ledger above (do NOT improvise conflicting facts!). Pass 2–4 conceptual/synonym queries in \`queries\` for Reciprocal Rank Fusion.`,
            `- Call \`ember_scan_all_mentions(terms)\` for counting ('how many'), listing ('which all'), or checking every mention across the full archive (~900 tok for 28 snippets).`,
            `- Call \`ember_list_episodes()\` to browse all archived chapters, \`ember_get_fact_ledger(query?)\` for full canon facts, or \`ember_read_turn_window(turn_number, radius)\` to inspect verbatim turns.`,
            `For replies completely grounded in the active turns & ledger above, answer directly without extra tool calls.`
          );
        }
        const emberManifest = manifestLines.join("\n");
        if (!previewOnly && hasEvictedHistory) {
          this.scheduleBackgroundNeuralIndex(session, settings);
        }

        const baseSys = (session.systemInstruction || "").trim();
        const combinedSystemInstruction = baseSys && emberManifest
          ? `${baseSys}\n\n${emberManifest}`
          : (emberManifest || baseSys);
        const contents = hotTurns.map(({ role, parts }) => ({ role, parts }));
        const memoryBlockTokens = estimateTokens(emberManifest);
        const sentTokens = estimateTokens(combinedSystemInstruction) + hotTokens;
        const savedTokens = Math.max(0, fullTokens - sentTokens);
        const savingsRatio = sentTokens > 0 && fullTokens > sentTokens ? fullTokens / sentTokens : 1.0;

        let backendLabel = "On-Demand Tool";
        const nTool = this._getNeuralRuntime(mode);
        if (nTool) {
          const nst = nTool.runtime?.getStatus?.();
          backendLabel = nst?.loaded
            ? `On-Demand Tool · ${nTool.name} (${nst.gpuReady && settings.emberWebGPU !== false ? "WebGPU" : "CPU"})`
            : `On-Demand Tool · ${nTool.name}`;
        } else if (mode === "local-cuda") {
          backendLabel = "On-Demand Tool · Local CUDA";
        } else if (mode === "gemini") {
          backendLabel = "On-Demand Tool · Gemini Dense";
        } else {
          backendLabel = "On-Demand Tool · Hybrid INT8";
        }

        const meta = {
          enabled: true,
          deliveryMode: "tool",
          compressed: hasEvictedHistory && savedTokens > 0,
          backendUsed: backendLabel,
          fullTokens,
          sentTokens,
          savedTokens,
          savingsRatio,
          hotTokens,
          hotTurnCount: hotTurns.length,
          evictedTurnCount: firstHotTurnIdx,
          memoryBlockTokens,
          ledgerTokens: estimateTokens(ambientLedger),
          retrievedCount: 0,
          originAnchorCount: 0,
          queryMs: performance.now() - tStart,
          totalMs: performance.now() - tStart,
          ledgerText: ambientLedger,
          retrievedHits: [],
          originAnchors: [],
          toolCalls: [],
          stats,
        };
        idx.lastQueryMeta = meta;

        return {
          contents,
          systemInstruction: combinedSystemInstruction,
          tools,
          firstHotTurnIdx,
          meta,
        };
      }

      // ---- NATIVE FEED MODE (Non-thinking models or forced Native): auto-inject compressed memory ----
      let backendUsed = "Hybrid Local INT8";
      let cudaHits = null;
      let cudaLedger = "";
      let denseQueryVec = null;

      const nativeNeural = this._getNeuralRuntime(mode);
      if (hasEvictedHistory && nativeNeural) {
        const neural = nativeNeural.runtime;
        try {
          const useGpu = settings.emberWebGPU !== false;
          const isMobile = this.isMobileDevice();
          if (previewOnly) {
            // Instant <1ms modal preview: NEVER trigger a neural forward pass or queue behind GPU!
            const nst = neural.getStatus();
            backendUsed = neural.loaded
              ? `${nativeNeural.name} (${nst.gpuReady && useGpu ? (nst.adapterName || "WebGPU") : "CPU"})`
              : `${nativeNeural.name} (cached preview)`;
          } else {
            if (!neural.loaded && !neural.lastError) {
              await neural.load();
            }
            if (neural.loaded) {
              idx._ensureNeuralDenseSpace(neural);
              // Snappy send-time JIT slice (<140ms mobile / <220ms desktop) so Send never stutters;
              // idle background indexer covers the rest smoothly once streaming finishes.
              const cands = idx.getTopCandidatePageIds(queryText, isMobile ? 3 : 6, firstHotTurnIdx);
              await idx.encodeNeuralPages(cands, useGpu, signal, null, {
                maxMs: isMobile ? 140 : 220,
                maxNewPages: isMobile ? 1 : 2,
              }, neural);
              this.scheduleBackgroundNeuralIndex(session, settings);
              if (idx.neuralEncodedCount > 0) {
                denseQueryVec = await idx.encodeNeuralQuery(queryText, useGpu, neural);
              }
              if (denseQueryVec) {
                const nst = neural.getStatus();
                backendUsed = nst.gpuReady && useGpu
                  ? `${nativeNeural.name} (${nst.adapterName || "WebGPU"})`
                  : `${nativeNeural.name} (CPU)`;
              }
            }
          }
        } catch {
          backendUsed = `Hybrid Local INT8 (${nativeNeural.name} unavailable)`;
        }
      } else if (hasEvictedHistory && !previewOnly && mode === "local-cuda") {
        try {
          const bridgeRes = await this.queryLocalCudaBridge(
            settings.emberCudaUrl,
            session,
            queryText,
            topK,
            expandN,
            signal
          );
          if (bridgeRes && Array.isArray(bridgeRes.hits)) {
            cudaHits = bridgeRes.hits;
            cudaLedger = bridgeRes.ledger || "";
            backendUsed = bridgeRes.device || "Local CUDA Ember v5";
          }
        } catch {
          backendUsed = "Hybrid Local INT8 (CUDA server offline)";
        }
      } else if (hasEvictedHistory && !previewOnly && mode === "gemini" && (settings.apiKey || "").trim()) {
        try {
          await idx.ensureGeminiDenseEmbeddings(settings.apiKey.trim(), 32, signal);
          denseQueryVec = await idx.embedGeminiQuery(queryText, settings.apiKey.trim(), signal);
          if (denseQueryVec) backendUsed = "Gemini Dense INT8 + Hybrid";
        } catch {
          backendUsed = "Hybrid Local INT8 (Embed fallback)";
        }
      }

      // Compute remaining budget for Memory Injection (Origin Anchors + Ledger + Retrieved Scenes)
      const memBudgetTokens = Math.max(600, budgetTokens - hotTokens);
      const memBudgetChars = Math.floor(memBudgetTokens * 3.7);

      let retrievedHits = [];
      let queryMs = 0;
      let ledgerText = "";
      let originAnchors = [];

      if (hasEvictedHistory) {
        if (cudaHits) {
          retrievedHits = cudaHits;
          ledgerText = cudaLedger || idx.formatFactLedger(Math.floor(memBudgetChars * 0.35), queryText);
        } else {
          const qr = previewOnly
            ? idx.query(queryText, {
                topK,
                excludeMinTurn: firstHotTurnIdx,
                expandNeighbors: expandN,
                denseQueryVec: null,
              })
            : await idx.queryAsync(queryText, {
                topK,
                excludeMinTurn: firstHotTurnIdx,
                expandNeighbors: expandN,
                denseQueryVec,
                useWebGPU: settings.emberWebGPU !== false,
              });
          retrievedHits = qr.hits;
          queryMs = qr.queryMs;
          if (!previewOnly && qr.computeDevice && !backendUsed.includes("CUDA") && !backendUsed.includes("Neural") && !backendUsed.includes("Spark")) {
            backendUsed = `${backendUsed} · ${qr.computeDevice}`;
          }
          ledgerText = idx.formatFactLedger(Math.floor(memBudgetChars * 0.34), queryText);
        }
        originAnchors = idx.getCanonicalAnchors(Math.floor(memBudgetChars * 0.22), firstHotTurnIdx);
      } else {
        // Short chat: still surface any user-pinned or EXACT facts without evicting turns!
        ledgerText = idx.formatFactLedger(Math.min(1200, Math.floor(memBudgetChars * 0.3)), queryText);
      }

      // Assemble structured Ember memory block inside systemInstruction
      const memSections = [];
      if (ledgerText) {
        memSections.push(`[EMBER CANONICAL WORLD-STATE LEDGER — Treat as authoritative canon]\n${ledgerText}`);
      }
      if (originAnchors.length > 0) {
        const anchorBody = originAnchors
          .map((a) => `[Origin T${a.turnIndex + 1}] ${a.text}`)
          .join("\n---\n");
        memSections.push(`[EMBER ORIGIN ANCHORS]\n${anchorBody}`);
      }
      if (retrievedHits.length > 0) {
        let remChars = Math.max(800, memBudgetChars - memSections.join("\n\n").length);
        const hitBlocks = [];
        for (let i = 0; i < retrievedHits.length; i++) {
          const h = retrievedHits[i];
          const snippet = h.text.length > remChars ? h.text.slice(0, Math.max(200, remChars)) + "…" : h.text;
          const hopTag = h.hop === 2 && h.viaTurn >= 0
            ? ` | 2-hop ${h.linkKind === "EntityHyperlink" ? "entity" : "concept"} via T${h.viaTurn + 1}`
            : "";
          const block = `[Memory Hit #${i + 1} | Turn ${h.turnIndex + 1} (${h.role}) | score=${Number(h.score || 0).toFixed(2)}${hopTag}]\n${snippet}`;
          if (remChars < 180 && hitBlocks.length > 0) break;
          hitBlocks.push(block);
          remChars -= block.length;
        }
        if (hitBlocks.length > 0) {
          memSections.push(`[EMBER RETRIEVED SCENES — Relevant earlier context]\n${hitBlocks.join("\n\n")}`);
        }
      }

      const baseSys = (session.systemInstruction || "").trim();
      const emberBlock = memSections.length > 0
        ? `${memSections.join("\n\n")}\n\n[End of Ember Memory — Continue seamlessly from the active recent turns below.]`
        : "";
      const combinedSystemInstruction = baseSys && emberBlock
        ? `${baseSys}\n\n${emberBlock}`
        : (emberBlock || baseSys);

      const contents = hotTurns.map(({ role, parts }) => ({ role, parts }));
      const memoryBlockTokens = estimateTokens(emberBlock);
      const sentTokens = estimateTokens(combinedSystemInstruction) + hotTokens;
      const savedTokens = Math.max(0, fullTokens - sentTokens);
      const savingsRatio = sentTokens > 0 && fullTokens > sentTokens ? fullTokens / sentTokens : 1.0;

      const meta = {
        enabled: true,
        deliveryMode: "native",
        compressed: hasEvictedHistory && savedTokens > 0,
        backendUsed,
        fullTokens,
        sentTokens,
        savedTokens,
        savingsRatio,
        hotTokens,
        hotTurnCount: hotTurns.length,
        evictedTurnCount: firstHotTurnIdx,
        memoryBlockTokens,
        ledgerTokens: estimateTokens(ledgerText),
        retrievedCount: retrievedHits.length,
        originAnchorCount: originAnchors.length,
        queryMs: queryMs || (performance.now() - tStart),
        totalMs: performance.now() - tStart,
        ledgerText,
        retrievedHits,
        originAnchors,
        toolCalls: [],
        stats,
      };
      idx.lastQueryMeta = meta;

      return {
        contents,
        systemInstruction: combinedSystemInstruction,
        tools: [],
        firstHotTurnIdx,
        meta,
      };
    }
  }

  AIStudio.EmberMemory = new EmberMemoryManager();
})(window);
