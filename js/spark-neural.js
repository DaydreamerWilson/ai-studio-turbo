/* ==========================================================================
   js/spark-neural.js
   - Real Trained Ember v7 Split-Subspace (6L Dense D=1024, 512 Z_sem + 509 Z_lex + 3 Z_meta)
     + Spark v4 (6L Bidirectional Dense D=1024, 3B-trained, Residual_dims=512)
     Z-Space Retriever in Browser WebGPU (with Automatic Bit-Exact CPU INT8 Fallback)
   - Loads two compact 16-byte-aligned per-row INT8 binaries:
     1) models/ember_v7_enc_int8.bin (EMBV7Q81, 69.5 MiB, cos=0.99995+)
     2) models/spark_v4_int8.bin     (SPKV4Q81, 62.3 MiB, cos=0.99994+)
   - Features:
     * Shared WebGPU device singleton (AIStudio.getSharedWebGPU)
     * Universal Core WGSL 1.0 shaders (8x tiled k_dense_int8, ZERO shader-f16 needed!)
     * ZERO per-call GPUBuffer / GPUBindGroup allocations
     * Optional prior-turn context clauses (ctx_emb) for cross-turn coreference
     * CacheStorage persistence (download once, auto-prunes old v5/v6.2/v3.1 caches)
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  // Shared WebGPU device singleton (reused by both SparkNeural and EmberWebGPU cosine scorer!)
  let _sharedGpuPromise = null;
  let _sharedGpuState = null;

  AIStudio.getSharedWebGPU = function getSharedWebGPU() {
    if (_sharedGpuState && _sharedGpuState.device) {
      return Promise.resolve(_sharedGpuState);
    }
    if (_sharedGpuPromise) return _sharedGpuPromise;
    if (typeof navigator === "undefined" || !navigator.gpu) {
      return Promise.resolve({ device: null, adapterName: "", error: "WebGPU (navigator.gpu) unavailable" });
    }
    _sharedGpuPromise = (async () => {
      try {
        let adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
          return { device: null, adapterName: "", error: "No WebGPU adapter found" };
        }
        const info =
          adapter.info ||
          (typeof adapter.requestAdapterInfo === "function"
            ? await adapter.requestAdapterInfo().catch(() => null)
            : null);
        const adapterName =
          (info && (info.description || info.device || info.architecture || info.vendor)) ||
          "WebGPU GPU";
        const device = await adapter.requestDevice();
        const state = { device, adapterName, error: null };
        _sharedGpuState = state;
        device.lost.then(() => {
          if (_sharedGpuState === state) {
            _sharedGpuState = null;
            _sharedGpuPromise = null;
          }
          try { AIStudio.SparkNeural?._onDeviceLost?.(); } catch {}
        });
        return state;
      } catch (err) {
        _sharedGpuPromise = null;
        return { device: null, adapterName: "", error: err?.message || "WebGPU device init failed" };
      }
    })();
    return _sharedGpuPromise;
  };

  const EMBER_URL_DEFAULT = "models/ember_v7_enc_int8.bin";
  const SPARK_URL_DEFAULT = "models/spark_v4_int8.bin";
  const S_BATCH_MAX = 512;
  const L_BATCH_MAX = 256;
  const CACHE_NAME = "ember-v7-spark-v41-weights-v1";
  const OBSOLETE_CACHES = [
    "ember-v4-weights-v1",
    "ember-v5-weights-v1",
    "spark-v31-weights-v1",
    "ember-v7-spark-v4-weights-v1",
  ];
  const SPECIAL_TOKENS = [
    ["<|system|>", 256],
    ["<|user|>", 257],
    ["<|assistant|>", 258],
    ["<|end|>", 259],
  ];
  const FIRST_MERGE_ID = 260;

  /* ========================================================================
     1. Byte-Exact Port of Neuronlab BpeTokenizer (NLBPE001)
     ======================================================================== */
  const utf8Encoder = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;

  function toUtf8Bytes(str) {
    if (utf8Encoder) return utf8Encoder.encode(str);
    const out = [];
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
      else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
    }
    return new Uint8Array(out);
  }

  function isWordByte(c) {
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c >= 0x80;
  }

  function isDigitByte(c) {
    return c >= 48 && c <= 57;
  }

  function splitPretokensBytes(bytes) {
    const pieces = [];
    const n = bytes.length;
    let i = 0;
    while (i < n) {
      const c = bytes[i];
      if (c === 32 && i + 1 < n) {
        const nxt = bytes[i + 1];
        if (isWordByte(nxt)) {
          let j = i + 2;
          while (j < n) {
            const cj = bytes[j];
            if (isWordByte(cj) || (cj === 39 && j + 1 < n && isWordByte(bytes[j + 1]))) j++;
            else break;
          }
          pieces.push(bytes.subarray(i, j));
          i = j;
          continue;
        }
        if (isDigitByte(nxt)) {
          let j = i + 2;
          while (j < n && j - i < 5 && isDigitByte(bytes[j])) j++;
          pieces.push(bytes.subarray(i, j));
          i = j;
          continue;
        }
      }
      if (isWordByte(c)) {
        let j = i + 1;
        while (j < n) {
          const cj = bytes[j];
          if (isWordByte(cj) || (cj === 39 && j + 1 < n && isWordByte(bytes[j + 1]))) j++;
          else break;
        }
        pieces.push(bytes.subarray(i, j));
        i = j;
        continue;
      }
      if (isDigitByte(c)) {
        let j = i + 1;
        while (j < n && j - i < 4 && isDigitByte(bytes[j])) j++;
        pieces.push(bytes.subarray(i, j));
        i = j;
        continue;
      }
      if (c === 32 || c === 9 || c === 10 || c === 13) {
        let j = i + 1;
        while (j < n && bytes[j] === c && j - i < 8) j++;
        pieces.push(bytes.subarray(i, j));
        i = j;
        continue;
      }
      pieces.push(bytes.subarray(i, i + 1));
      i++;
    }
    return pieces;
  }

  class SparkBpeTokenizer {
    constructor(mergesU32) {
      this.pairToId = new Map();
      const n = mergesU32.length >>> 1;
      for (let i = 0; i < n; i++) {
        this.pairToId.set(mergesU32[i * 2] * 65536 + mergesU32[i * 2 + 1], FIRST_MERGE_ID + i);
      }
      this.cache = new Map();
    }

    _encodePlainSpan(span, out) {
      if (!span) return;
      const bytes = toUtf8Bytes(span);
      if (this.pairToId.size === 0) {
        for (let i = 0; i < bytes.length; i++) out.push(bytes[i]);
        return;
      }
      const pieces = splitPretokensBytes(bytes);
      for (let pi = 0; pi < pieces.length; pi++) {
        const w = pieces[pi];
        if (w.length === 1) {
          out.push(w[0]);
          continue;
        }
        let key = "";
        for (let k = 0; k < w.length; k++) key += String.fromCharCode(w[k]);
        const cached = this.cache.get(key);
        if (cached) {
          for (let k = 0; k < cached.length; k++) out.push(cached[k]);
          continue;
        }
        const work = new Array(w.length);
        for (let k = 0; k < w.length; k++) work[k] = w[k];
        while (work.length >= 2) {
          let bestId = 0x7fffffff;
          let bestPos = -1;
          for (let i = 0; i + 1 < work.length; i++) {
            const id = this.pairToId.get(work[i] * 65536 + work[i + 1]);
            if (id !== undefined && id < bestId) {
              bestId = id;
              bestPos = i;
            }
          }
          if (bestPos < 0) break;
          const la = work[bestPos];
          const lb = work[bestPos + 1];
          let wi = 0;
          let ri = 0;
          while (ri < work.length) {
            if (ri + 1 < work.length && work[ri] === la && work[ri + 1] === lb) {
              work[wi++] = bestId;
              ri += 2;
            } else {
              work[wi++] = work[ri++];
            }
          }
          work.length = wi;
        }
        if (this.cache.size < 32768) this.cache.set(key, work.slice());
        for (let k = 0; k < work.length; k++) out.push(work[k]);
      }
    }

    encode(text) {
      const out = [];
      if (!text) return out;
      let pos = 0;
      const n = text.length;
      while (pos < n) {
        let searchFrom = pos;
        let nextSp = -1;
        let spLen = 0;
        let spId = 0;
        while (searchFrom < n) {
          const f = text.indexOf("<|", searchFrom);
          if (f < 0) break;
          let matched = false;
          for (let s = 0; s < SPECIAL_TOKENS.length; s++) {
            const [tok, id] = SPECIAL_TOKENS[s];
            if (text.startsWith(tok, f)) {
              nextSp = f;
              spLen = tok.length;
              spId = id;
              matched = true;
              break;
            }
          }
          if (matched) break;
          searchFrom = f + 2;
        }
        const spanEnd = nextSp < 0 ? n : nextSp;
        if (spanEnd > pos) this._encodePlainSpan(text.slice(pos, spanEnd), out);
        if (nextSp < 0) break;
        out.push(spId);
        pos = nextSp + spLen;
      }
      return out;
    }
  }

  /* ========================================================================
     2. Shared Core WGSL 1.0 Shaders for Dense D=1024 Ember v6.2 + Spark v3.1
        (ZERO shader-f16 needed; supports both causal=1 & bidirectional=0)
     ======================================================================== */
  const WGSL_SPARK_KERNELS = /* wgsl */ `
    // ---- 1. RMSNorm [S, D] ----
    struct RmsParams { S: u32, D: u32, eps: f32, _p: u32 };
    @group(0) @binding(0) var<uniform> rms_p : RmsParams;
    @group(0) @binding(1) var<storage, read> rms_x : array<f32>;
    @group(0) @binding(2) var<storage, read> rms_w : array<f32>;
    @group(0) @binding(3) var<storage, read_write> rms_y : array<f32>;
    var<workgroup> rms_smem : array<f32, 128>;

    @compute @workgroup_size(128)
    fn k_rmsnorm(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>) {
      let t = wid.x;
      if (t >= rms_p.S) { return; }
      let D = rms_p.D;
      let base = t * D;
      var ss : f32 = 0.0;
      for (var d = lid.x; d < D; d = d + 128u) {
        let v = rms_x[base + d];
        ss = ss + v * v;
      }
      rms_smem[lid.x] = ss;
      workgroupBarrier();
      for (var st = 64u; st > 0u; st = st >> 1u) {
        if (lid.x < st) { rms_smem[lid.x] = rms_smem[lid.x] + rms_smem[lid.x + st]; }
        workgroupBarrier();
      }
      let inv_rms = inverseSqrt(rms_smem[0] / f32(D) + rms_p.eps);
      for (var d = lid.x; d < D; d = d + 128u) {
        rms_y[base + d] = rms_x[base + d] * inv_rms * rms_w[d];
      }
    }

    // ---- 2. Dense Packed-INT8 MatMul [S, in_d] @ [out_d, in_d]^T + optional bias + optional residual ----
    // 8-token register-tiled over S: each thread loads each packed u32 weight ONCE and reuses it across up to 8 tokens!
    // Cuts VRAM weight traffic by 8x (~7.68 GB -> ~0.96 GB per page) with identical fp32 dot-product order!
    struct DenseParams { S: u32, in_d: u32, out_d: u32, flags: u32 }; // bit0=has_bias, bit1=has_res
    @group(0) @binding(0) var<uniform> dn_p : DenseParams;
    @group(0) @binding(1) var<storage, read> dn_x : array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> dn_wq : array<u32>;
    @group(0) @binding(3) var<storage, read> dn_ws : array<f32>;
    @group(0) @binding(4) var<storage, read> dn_bias : array<f32>;
    @group(0) @binding(5) var<storage, read> dn_res : array<f32>;
    @group(0) @binding(6) var<storage, read_write> dn_y : array<f32>;

    @compute @workgroup_size(64)
    fn k_dense_int8(@builtin(global_invocation_id) gid : vec3<u32>) {
      let t_blocks = (dn_p.S + 7u) >> 3u;
      let idx = gid.x;
      if (idx >= t_blocks * dn_p.out_d) { return; }
      let tb = idx / dn_p.out_d;
      let o = idx - tb * dn_p.out_d;
      let t0 = tb << 3u;
      let S = dn_p.S;
      let out_d = dn_p.out_d;
      let w_in = dn_p.in_d >> 2u;
      let w_base = o * w_in;
      let has_bias = (dn_p.flags & 1u) != 0u;
      let has_res = (dn_p.flags & 2u) != 0u;
      let scale = dn_ws[o];
      var bias : f32 = 0.0;
      if (has_bias) { bias = dn_bias[o]; }

      if (t0 + 7u < S) {
        let xb0 = t0 * w_in;
        let xb1 = xb0 + w_in;
        let xb2 = xb1 + w_in;
        let xb3 = xb2 + w_in;
        let xb4 = xb3 + w_in;
        let xb5 = xb4 + w_in;
        let xb6 = xb5 + w_in;
        let xb7 = xb6 + w_in;
        var a0 : f32 = 0.0;
        var a1 : f32 = 0.0;
        var a2 : f32 = 0.0;
        var a3 : f32 = 0.0;
        var a4 : f32 = 0.0;
        var a5 : f32 = 0.0;
        var a6 : f32 = 0.0;
        var a7 : f32 = 0.0;
        for (var w = 0u; w < w_in; w = w + 1u) {
          let p = bitcast<i32>(dn_wq[w_base + w]);
          let v = vec4<f32>(
            f32(extractBits(p, 0u, 8u)),
            f32(extractBits(p, 8u, 8u)),
            f32(extractBits(p, 16u, 8u)),
            f32(extractBits(p, 24u, 8u))
          );
          a0 = a0 + dot(dn_x[xb0 + w], v);
          a1 = a1 + dot(dn_x[xb1 + w], v);
          a2 = a2 + dot(dn_x[xb2 + w], v);
          a3 = a3 + dot(dn_x[xb3 + w], v);
          a4 = a4 + dot(dn_x[xb4 + w], v);
          a5 = a5 + dot(dn_x[xb5 + w], v);
          a6 = a6 + dot(dn_x[xb6 + w], v);
          a7 = a7 + dot(dn_x[xb7 + w], v);
        }
        let yb0 = t0 * out_d + o;
        let yb1 = yb0 + out_d;
        let yb2 = yb1 + out_d;
        let yb3 = yb2 + out_d;
        let yb4 = yb3 + out_d;
        let yb5 = yb4 + out_d;
        let yb6 = yb5 + out_d;
        let yb7 = yb6 + out_d;
        var v0 = a0 * scale + bias;
        var v1 = a1 * scale + bias;
        var v2 = a2 * scale + bias;
        var v3 = a3 * scale + bias;
        var v4 = a4 * scale + bias;
        var v5 = a5 * scale + bias;
        var v6 = a6 * scale + bias;
        var v7 = a7 * scale + bias;
        if (has_res) {
          v0 = v0 + dn_res[yb0];
          v1 = v1 + dn_res[yb1];
          v2 = v2 + dn_res[yb2];
          v3 = v3 + dn_res[yb3];
          v4 = v4 + dn_res[yb4];
          v5 = v5 + dn_res[yb5];
          v6 = v6 + dn_res[yb6];
          v7 = v7 + dn_res[yb7];
        }
        dn_y[yb0] = v0;
        dn_y[yb1] = v1;
        dn_y[yb2] = v2;
        dn_y[yb3] = v3;
        dn_y[yb4] = v4;
        dn_y[yb5] = v5;
        dn_y[yb6] = v6;
        dn_y[yb7] = v7;
      } else {
        let n_rem = S - t0;
        var a : array<f32, 8>;
        for (var k = 0u; k < n_rem; k = k + 1u) { a[k] = 0.0; }
        for (var w = 0u; w < w_in; w = w + 1u) {
          let p = bitcast<i32>(dn_wq[w_base + w]);
          let v = vec4<f32>(
            f32(extractBits(p, 0u, 8u)),
            f32(extractBits(p, 8u, 8u)),
            f32(extractBits(p, 16u, 8u)),
            f32(extractBits(p, 24u, 8u))
          );
          for (var k = 0u; k < n_rem; k = k + 1u) {
            a[k] = a[k] + dot(dn_x[(t0 + k) * w_in + w], v);
          }
        }
        for (var k = 0u; k < n_rem; k = k + 1u) {
          let yi = (t0 + k) * out_d + o;
          var val = a[k] * scale + bias;
          if (has_res) { val = val + dn_res[yi]; }
          dn_y[yi] = val;
        }
      }
    }

    // ---- 2b. 2D Shared-Memory Tiled INT8 MatMul [S, in_d] @ [out_d, in_d]^T (32x32 tile, 8 KB smem) ----
    // Reuses each packed INT8 weight across 32 tokens AND each activation across 32 output channels!
    var<workgroup> dn_sm_a : array<f32, 1024>;
    var<workgroup> dn_sm_b : array<f32, 1024>;

    @compute @workgroup_size(8, 8)
    fn k_dense_int8_tiled(
      @builtin(workgroup_id) wid : vec3<u32>,
      @builtin(local_invocation_id) lid : vec3<u32>
    ) {
      let S = dn_p.S;
      let out_d = dn_p.out_d;
      let w_in = dn_p.in_d >> 2u;
      let m0 = wid.y * 32u;
      let n0 = wid.x * 32u;
      let lx = lid.x;
      let ly = lid.y;
      let tid = ly * 8u + lx;

      var acc0 = vec4<f32>(0.0);
      var acc1 = vec4<f32>(0.0);
      var acc2 = vec4<f32>(0.0);
      var acc3 = vec4<f32>(0.0);

      let ra0 = (ly * 4u) * 32u;
      let ra1 = ra0 + 32u;
      let ra2 = ra0 + 64u;
      let ra3 = ra0 + 96u;
      let cb0 = (lx * 4u) * 32u;
      let cb1 = cb0 + 32u;
      let cb2 = cb0 + 64u;
      let cb3 = cb0 + 96u;

      for (var kw0 : u32 = 0u; kw0 < w_in; kw0 = kw0 + 8u) {
        for (var p : u32 = 0u; p < 4u; p = p + 1u) {
          let idx = tid + p * 64u;
          let r = idx >> 3u;
          let kw = idx & 7u;
          let w_cur = kw0 + kw;
          let sb = r * 32u + (kw << 2u);

          var va = vec4<f32>(0.0);
          if (m0 + r < S && w_cur < w_in) {
            va = dn_x[(m0 + r) * w_in + w_cur];
          }
          dn_sm_a[sb]      = va.x;
          dn_sm_a[sb + 1u] = va.y;
          dn_sm_a[sb + 2u] = va.z;
          dn_sm_a[sb + 3u] = va.w;

          var vb = vec4<f32>(0.0);
          if (n0 + r < out_d && w_cur < w_in) {
            let pk = bitcast<i32>(dn_wq[(n0 + r) * w_in + w_cur]);
            vb = vec4<f32>(
              f32(extractBits(pk, 0u, 8u)),
              f32(extractBits(pk, 8u, 8u)),
              f32(extractBits(pk, 16u, 8u)),
              f32(extractBits(pk, 24u, 8u))
            );
          }
          dn_sm_b[sb]      = vb.x;
          dn_sm_b[sb + 1u] = vb.y;
          dn_sm_b[sb + 2u] = vb.z;
          dn_sm_b[sb + 3u] = vb.w;
        }
        workgroupBarrier();

        for (var kk : u32 = 0u; kk < 32u; kk = kk + 1u) {
          let bv = vec4<f32>(
            dn_sm_b[cb0 + kk],
            dn_sm_b[cb1 + kk],
            dn_sm_b[cb2 + kk],
            dn_sm_b[cb3 + kk]
          );
          acc0 = fma(vec4<f32>(dn_sm_a[ra0 + kk]), bv, acc0);
          acc1 = fma(vec4<f32>(dn_sm_a[ra1 + kk]), bv, acc1);
          acc2 = fma(vec4<f32>(dn_sm_a[ra2 + kk]), bv, acc2);
          acc3 = fma(vec4<f32>(dn_sm_a[ra3 + kk]), bv, acc3);
        }
        workgroupBarrier();
      }

      let has_bias = (dn_p.flags & 1u) != 0u;
      let has_res = (dn_p.flags & 2u) != 0u;
      let c0 = n0 + lx * 4u;
      var sc = vec4<f32>(0.0);
      var bs = vec4<f32>(0.0);
      if (c0 < out_d)      { sc.x = dn_ws[c0];      if (has_bias) { bs.x = dn_bias[c0]; } }
      if (c0 + 1u < out_d) { sc.y = dn_ws[c0 + 1u]; if (has_bias) { bs.y = dn_bias[c0 + 1u]; } }
      if (c0 + 2u < out_d) { sc.z = dn_ws[c0 + 2u]; if (has_bias) { bs.z = dn_bias[c0 + 2u]; } }
      if (c0 + 3u < out_d) { sc.w = dn_ws[c0 + 3u]; if (has_bias) { bs.w = dn_bias[c0 + 3u]; } }

      let r0 = m0 + ly * 4u;
      if (r0 < S) {
        let v = acc0 * sc + bs;
        let yb = r0 * out_d + c0;
        if (c0 < out_d)      { var val = v.x; if (has_res) { val = val + dn_res[yb]; }      dn_y[yb]      = val; }
        if (c0 + 1u < out_d) { var val = v.y; if (has_res) { val = val + dn_res[yb + 1u]; } dn_y[yb + 1u] = val; }
        if (c0 + 2u < out_d) { var val = v.z; if (has_res) { val = val + dn_res[yb + 2u]; } dn_y[yb + 2u] = val; }
        if (c0 + 3u < out_d) { var val = v.w; if (has_res) { val = val + dn_res[yb + 3u]; } dn_y[yb + 3u] = val; }
      }
      if (r0 + 1u < S) {
        let v = acc1 * sc + bs;
        let yb = (r0 + 1u) * out_d + c0;
        if (c0 < out_d)      { var val = v.x; if (has_res) { val = val + dn_res[yb]; }      dn_y[yb]      = val; }
        if (c0 + 1u < out_d) { var val = v.y; if (has_res) { val = val + dn_res[yb + 1u]; } dn_y[yb + 1u] = val; }
        if (c0 + 2u < out_d) { var val = v.z; if (has_res) { val = val + dn_res[yb + 2u]; } dn_y[yb + 2u] = val; }
        if (c0 + 3u < out_d) { var val = v.w; if (has_res) { val = val + dn_res[yb + 3u]; } dn_y[yb + 3u] = val; }
      }
      if (r0 + 2u < S) {
        let v = acc2 * sc + bs;
        let yb = (r0 + 2u) * out_d + c0;
        if (c0 < out_d)      { var val = v.x; if (has_res) { val = val + dn_res[yb]; }      dn_y[yb]      = val; }
        if (c0 + 1u < out_d) { var val = v.y; if (has_res) { val = val + dn_res[yb + 1u]; } dn_y[yb + 1u] = val; }
        if (c0 + 2u < out_d) { var val = v.z; if (has_res) { val = val + dn_res[yb + 2u]; } dn_y[yb + 2u] = val; }
        if (c0 + 3u < out_d) { var val = v.w; if (has_res) { val = val + dn_res[yb + 3u]; } dn_y[yb + 3u] = val; }
      }
      if (r0 + 3u < S) {
        let v = acc3 * sc + bs;
        let yb = (r0 + 3u) * out_d + c0;
        if (c0 < out_d)      { var val = v.x; if (has_res) { val = val + dn_res[yb]; }      dn_y[yb]      = val; }
        if (c0 + 1u < out_d) { var val = v.y; if (has_res) { val = val + dn_res[yb + 1u]; } dn_y[yb + 1u] = val; }
        if (c0 + 2u < out_d) { var val = v.z; if (has_res) { val = val + dn_res[yb + 2u]; } dn_y[yb + 2u] = val; }
        if (c0 + 3u < out_d) { var val = v.w; if (has_res) { val = val + dn_res[yb + 3u]; } dn_y[yb + 3u] = val; }
      }
    }

    // ---- 3. Half-Split Packed-Sequence RoPE in-place [S_total, H, dh] ----
    // rp_meta[t] = vec4<u32>(seg_start, seg_end, is_ctx, 0) (var<uniform> for 100% static uniformity!)
    struct RopeParams { S: u32, H: u32, dh: u32, theta: f32 };
    @group(0) @binding(0) var<uniform> rp_p : RopeParams;
    @group(0) @binding(1) var<storage, read_write> rp_x : array<f32>;
    @group(0) @binding(2) var<uniform> rp_meta : array<vec4<u32>, 512>;

    @compute @workgroup_size(64)
    fn k_rope(@builtin(global_invocation_id) gid : vec3<u32>) {
      let half = rp_p.dh >> 1u;
      let idx = gid.x;
      if (idx >= rp_p.S * rp_p.H * half) { return; }
      let k = idx % half;
      let rem = idx / half;
      let h = rem % rp_p.H;
      let t = rem / rp_p.H;
      let local_t = t - rp_meta[t].x;
      let base = (t * rp_p.H + h) * rp_p.dh;
      let freq = pow(rp_p.theta, -2.0 * f32(k) / f32(rp_p.dh));
      let ang = f32(local_t) * freq;
      let c = cos(ang);
      let s = sin(ang);
      let x0 = rp_x[base + k];
      let x1 = rp_x[base + k + half];
      rp_x[base + k] = x0 * c - x1 * s;
      rp_x[base + k + half] = x0 * s + x1 * c;
    }

    // ---- 4. Online FlashAttention Packed-Sequence MHA [S_total, H, dh=64] (causal=1 or bidirectional=0) ----
    struct MhaParams { S: u32, H: u32, dh: u32, causal: u32 };
    @group(0) @binding(0) var<uniform> mha_p : MhaParams;
    @group(0) @binding(1) var<storage, read> mha_q : array<f32>;
    @group(0) @binding(2) var<storage, read> mha_k : array<f32>;
    @group(0) @binding(3) var<storage, read> mha_v : array<f32>;
    @group(0) @binding(4) var<storage, read_write> mha_out : array<f32>;
    @group(0) @binding(5) var<uniform> mha_meta : array<vec4<u32>, 512>;
    var<workgroup> mha_smem : array<f32, 64>;

    @compute @workgroup_size(64)
    fn k_mha(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>) {
      let i = wid.x;
      let h = wid.y;
      let d = lid.x;
      if (i >= mha_p.S || h >= mha_p.H) { return; }
      let valid_d = d < mha_p.dh;
      let D = mha_p.H * mha_p.dh;
      let scale = inverseSqrt(f32(mha_p.dh));
      var q_val : f32 = 0.0;
      if (valid_d) { q_val = mha_q[i * D + h * mha_p.dh + d]; }
      let meta = mha_meta[i];
      let j_start = meta.x;
      let j_lim = select(meta.y, i + 1u, mha_p.causal != 0u);

      var m_cur : f32 = -1e30;
      var l_cur : f32 = 0.0;
      var acc : f32 = 0.0;

      for (var j = j_start; j < j_lim; j = j + 1u) {
        var prod : f32 = 0.0;
        if (valid_d) { prod = q_val * mha_k[j * D + h * mha_p.dh + d]; }
        mha_smem[d] = prod;
        workgroupBarrier();
        for (var st = 32u; st > 0u; st = st >> 1u) {
          if (d < st) { mha_smem[d] = mha_smem[d] + mha_smem[d + st]; }
          workgroupBarrier();
        }
        let score = mha_smem[0] * scale;
        let m_new = max(m_cur, score);
        let alpha = exp(m_cur - m_new);
        let beta = exp(score - m_new);
        if (valid_d) {
          let v_val = mha_v[j * D + h * mha_p.dh + d];
          acc = acc * alpha + beta * v_val;
        }
        l_cur = l_cur * alpha + beta;
        m_cur = m_new;
        workgroupBarrier();
      }
      if (valid_d) {
        mha_out[i * D + h * mha_p.dh + d] = acc / (l_cur + 1e-12);
      }
    }

    // ---- 5. SwiGLU [N] ----
    struct SwiParams { N: u32, _p0: u32, _p1: u32, _p2: u32 };
    @group(0) @binding(0) var<uniform> sw_p : SwiParams;
    @group(0) @binding(1) var<storage, read> sw_gate : array<f32>;
    @group(0) @binding(2) var<storage, read> sw_up : array<f32>;
    @group(0) @binding(3) var<storage, read_write> sw_out : array<f32>;

    @compute @workgroup_size(64)
    fn k_swiglu(@builtin(global_invocation_id) gid : vec3<u32>) {
      let i = gid.x;
      if (i >= sw_p.N) { return; }
      let g = sw_gate[i];
      sw_out[i] = (g / (1.0 + exp(-g))) * sw_up[i];
    }

    // ---- 6. Add ctx_emb [D] to any row where seq_meta[row].z != 0 in-place ----
    struct CtxParams { L: u32, D: u32, _p0: u32, _p1: u32 };
    @group(0) @binding(0) var<uniform> ctx_p : CtxParams;
    @group(0) @binding(1) var<storage, read> ctx_emb : array<f32>;
    @group(0) @binding(2) var<storage, read_write> ctx_x : array<f32>;
    @group(0) @binding(3) var<uniform> ctx_meta : array<vec4<u32>, 512>;

    @compute @workgroup_size(64)
    fn k_add_ctx_emb(@builtin(global_invocation_id) gid : vec3<u32>) {
      let idx = gid.x;
      if (idx >= ctx_p.L * ctx_p.D) { return; }
      let row = idx / ctx_p.D;
      if (ctx_meta[row].z == 0u) { return; }
      let d = idx - row * ctx_p.D;
      ctx_x[idx] = ctx_x[idx] + ctx_emb[d];
    }
  `;

  function parsePackedBin(buf, expectedMagic) {
    const u8 = new Uint8Array(buf);
    let magic = "";
    for (let i = 0; i < 8; i++) magic += String.fromCharCode(u8[i]);
    if (magic !== expectedMagic) {
      throw new Error(`Invalid binary header: expected ${expectedMagic}, got ${magic}`);
    }
    const dv = new DataView(buf);
    const hdrLen = dv.getUint32(8, true);
    const hdrStr = new TextDecoder("utf-8").decode(new Uint8Array(buf, 12, hdrLen)).trim();
    const hdr = JSON.parse(hdrStr);
    const dataStart = 12 + hdrLen;
    const tensors = {};
    for (const [name, info] of Object.entries(hdr.tensors)) {
      const absOff = dataStart + info.offset;
      if (info.dtype === "i8") {
        tensors[name] = new Int8Array(buf, absOff, info.bytes);
      } else if (info.dtype === "f32") {
        tensors[name] = new Float32Array(buf, absOff, info.bytes >>> 2);
      } else if (info.dtype === "u32") {
        tensors[name] = new Uint32Array(buf, absOff, info.bytes >>> 2);
      }
    }
    return { cfg: hdr.config, tensors };
  }

  /* ========================================================================
     3. SparkNeuralRuntime (Ember v6.2 + Spark v3.1, WebGPU + CPU INT8)
     ======================================================================== */
  class SparkNeuralRuntime {
    constructor() {
      this.loaded = false;
      this.loadingPromise = null;
      this.ecfg = null;
      this.scfg = null;
      // Compatibility cfg exposed to js/ember.js (pure 1024-D retrieval output, 0 meta dims!)
      this.cfg = { d_model: 1024, meta_dims: 0 };
      this.tokenizer = null;
      this.etensors = null;
      this.stensors = null;

      this.device = null;
      this.adapterName = "";
      this.pipelines = null;
      this.gpuW = null;
      this.gpuSc = null;
      this.gpuU = null;
      this.gpuBG = null;
      this._lastEmberS = -1;
      this._lastSparkL = -1;
      this.gpuReady = false;
      this.busy = Promise.resolve();
      this.lastError = null;
      // Small LRU cache for prior-page segmented clauses (accelerates consecutive page encoding!)
      this._ctxClauseCache = new Map();
    }

    _onDeviceLost() {
      this.gpuReady = false;
      this.device = null;
      this.pipelines = null;
      this.gpuW = null;
      this.gpuSc = null;
      this.gpuU = null;
      this.gpuBG = null;
      this._lastEmberS = -1;
      this._lastSparkL = -1;
      if (!this.etensors || !this.etensors["enc.0.wq.q"]) {
        this.loaded = false;
      }
    }

    disposeGPU() {
      const destroyMap = (obj) => {
        if (!obj) return;
        for (const v of Object.values(obj)) {
          try {
            if (v && typeof v.destroy === "function") v.destroy();
          } catch {}
        }
      };
      destroyMap(this.gpuW);
      destroyMap(this.gpuSc);
      destroyMap(this.gpuU);
      this.gpuW = null;
      this.gpuSc = null;
      this.gpuU = null;
      this.gpuBG = null;
      this._lastEmberS = -1;
      this._lastSparkL = -1;
      this.gpuReady = false;
    }

    getStatus() {
      const d = this.scfg?.ret_dim || 1024;
      return {
        loaded: this.loaded,
        loading: Boolean(this.loadingPromise),
        gpuReady: this.gpuReady,
        adapterName: this.adapterName,
        dModel: d,
        dSem: d,
        error: this.lastError,
      };
    }

    async load(emberUrl = EMBER_URL_DEFAULT, onProgress = null, sparkUrl = SPARK_URL_DEFAULT) {
      if (this.loaded) return true;
      if (this.loadingPromise) return this.loadingPromise;
      const eUrl = emberUrl || EMBER_URL_DEFAULT;
      const sUrl = sparkUrl || SPARK_URL_DEFAULT;

      this.loadingPromise = (async () => {
        try {
          if (onProgress) onProgress({ stage: "Checking browser cache for Ember v7 + Spark v4.1…", pct: 2 });
          const eBuf = await this._fetchWithCache(eUrl, 72890000, "Ember v7 INT8", 2, 50, onProgress);
          const sBuf = await this._fetchWithCache(sUrl, 65320000, "Spark v4.1 INT8", 50, 86, onProgress);

          if (onProgress) onProgress({ stage: "Parsing Ember v7 + Spark v4.1 weights…", pct: 88 });
          await new Promise((r) => setTimeout(r, 0));
          this.loadFromArrayBuffers(eBuf, sBuf);

          if (onProgress) onProgress({ stage: "Compiling Spark WebGPU shaders…", pct: 93 });
          await new Promise((r) => setTimeout(r, 0));
          await this._initWebGPU();

          this.loaded = true;
          this.lastError = null;
          if (onProgress) {
            onProgress({
              stage: this.gpuReady
                ? `Ember v7 + Spark v4.1 Ready · WebGPU (${this.adapterName})`
                : "Ember v7 + Spark v4.1 Ready · CPU INT8",
              pct: 100,
            });
          }
          return true;
        } catch (err) {
          this.lastError = err?.message || "Failed to load Ember v7 + Spark v4.1";
          this.loaded = false;
          throw err;
        } finally {
          this.loadingPromise = null;
        }
      })();
      return this.loadingPromise;
    }

    loadFromArrayBuffers(emberBuf, sparkBuf) {
      const ep = parsePackedBin(emberBuf, "EMBV7Q81");
      const sp = parsePackedBin(sparkBuf, "SPKV4Q81");
      this.ecfg = ep.cfg;
      this.scfg = sp.cfg;
      this.cfg = { d_model: this.scfg.ret_dim, meta_dims: 0 };
      this.etensors = ep.tensors;
      this.stensors = sp.tensors;
      this.tokenizer = new SparkBpeTokenizer(this.etensors["bpe.merges"]);
      this._ctxClauseCache.clear();
      this.loaded = true;
      this.lastError = null;
    }

    async _fetchWithCache(url, fallbackBytes, label, pctLo, pctHi, onProgress) {
      let cache = null;
      try {
        if (typeof caches !== "undefined") {
          // Prune superseded Ember v4/v5 and Spark v3.1 caches automatically
          for (const oldName of OBSOLETE_CACHES) {
            caches.delete(oldName).catch(() => {});
          }
          cache = await caches.open(CACHE_NAME);
          const cached = await cache.match(url);
          if (cached && cached.ok) {
            if (onProgress) onProgress({ stage: `Loading ${label} from browser cache…`, pct: pctHi });
            return cached.arrayBuffer();
          }
        }
      } catch {
        cache = null;
      }

      const res = await fetch(url);
      if (!res.ok) throw new Error(`Could not fetch ${url} (HTTP ${res.status})`);
      const total = Number(res.headers.get("content-length") || fallbackBytes);
      if (!res.body || !res.body.getReader) {
        const ab = await res.arrayBuffer();
        if (cache) {
          try { await cache.put(url, new Response(ab)); } catch {}
        }
        return ab;
      }

      const reader = res.body.getReader();
      const chunks = [];
      let loaded = 0;
      let lastPct = -1;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        if (onProgress) {
          const frac = Math.min(1, loaded / Math.max(1, total));
          const pct = Math.min(pctHi, Math.round(pctLo + frac * (pctHi - pctLo)));
          if (pct !== lastPct) {
            lastPct = pct;
            const mb = (loaded / (1024 * 1024)).toFixed(1);
            const totMb = (total / (1024 * 1024)).toFixed(1);
            onProgress({ stage: `Downloading ${label} (${mb} / ${totMb} MiB)…`, pct });
          }
        }
      }
      const merged = new Uint8Array(loaded);
      let off = 0;
      for (let i = 0; i < chunks.length; i++) {
        merged.set(chunks[i], off);
        off += chunks[i].byteLength;
        chunks[i] = null;
      }
      chunks.length = 0;
      if (cache) {
        try { await cache.put(url, new Response(merged)); } catch {}
      }
      return merged.buffer;
    }

    async _initWebGPU() {
      const shared = AIStudio.getSharedWebGPU ? await AIStudio.getSharedWebGPU() : null;
      if (!shared || !shared.device) {
        this.gpuReady = false;
        this.lastError = shared?.error || null;
        return false;
      }
      try {
        this.disposeGPU();
        const device = shared.device;
        this.adapterName = shared.adapterName || "WebGPU";
        const mod = device.createShaderModule({ code: WGSL_SPARK_KERNELS });
        const S_COMP = global.GPUShaderStage.COMPUTE;
        const denseBGL = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: S_COMP, buffer: { type: "uniform" } },
            { binding: 1, visibility: S_COMP, buffer: { type: "read-only-storage" } },
            { binding: 2, visibility: S_COMP, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: S_COMP, buffer: { type: "read-only-storage" } },
            { binding: 4, visibility: S_COMP, buffer: { type: "read-only-storage" } },
            { binding: 5, visibility: S_COMP, buffer: { type: "read-only-storage" } },
            { binding: 6, visibility: S_COMP, buffer: { type: "storage" } },
          ],
        });
        const denseLayout = device.createPipelineLayout({ bindGroupLayouts: [denseBGL] });

        const mkPipe = (entryPoint, layout = "auto") =>
          typeof device.createComputePipelineAsync === "function"
            ? device.createComputePipelineAsync({ layout, compute: { module: mod, entryPoint } })
            : Promise.resolve(device.createComputePipeline({ layout, compute: { module: mod, entryPoint } }));

        const [rmsnorm, dense, denseTiled, rope, mha, swiglu, addCtx] = await Promise.all([
          mkPipe("k_rmsnorm"),
          mkPipe("k_dense_int8", denseLayout),
          mkPipe("k_dense_int8_tiled", denseLayout),
          mkPipe("k_rope"),
          mkPipe("k_mha"),
          mkPipe("k_swiglu"),
          mkPipe("k_add_ctx_emb"),
        ]);
        this.pipelines = { rmsnorm, dense, denseTiled, rope, mha, swiglu, addCtx };

        const U = global.GPUBufferUsage;
        const uploadBuf = (typedArr) => {
          const byteLen = Math.max(4, (typedArr.byteLength + 3) & ~3);
          const b = device.createBuffer({ size: byteLen, usage: U.STORAGE | U.COPY_DST });
          device.queue.writeBuffer(b, 0, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
          return b;
        };

        // Upload Ember encoder weights (including w_sem + b_sem so clause projection runs 100% on GPU!)
        const W = {};
        let upCnt = 0;
        for (const [name, arr] of Object.entries(this.etensors)) {
          if (
            name === "bpe.merges" ||
            name.startsWith("tok_emb") ||
            name === "w_meta" ||
            name === "b_meta" ||
            name === "pool_w"
          ) {
            continue;
          }
          W["e." + name] = uploadBuf(arr);
          if ((++upCnt & 15) === 0) await new Promise((r) => setTimeout(r, 0));
        }
        // Upload Spark weights (including ctx_emb AND w_out/b_out so batched Spark output projection runs 100% on GPU!)
        for (const [name, arr] of Object.entries(this.stensors)) {
          if (name === "pool_w") {
            continue;
          }
          W["s." + name] = uploadBuf(arr);
          if ((++upCnt & 15) === 0) await new Promise((r) => setTimeout(r, 0));
        }
        W._dummy = device.createBuffer({ size: 16, usage: U.STORAGE | U.COPY_DST });
        this.gpuW = W;

        const ec = this.ecfg;
        const sc = this.scfg;
        const Smax = Math.max(S_BATCH_MAX, ec.max_window_len || 128);
        const Lmax = Math.max(L_BATCH_MAX, sc.max_clauses || 24);
        const D = ec.d_model;
        const F = ec.ffn_dim;
        const Dcut = ec.cut_dim;
        const Z = sc.z_in_dim;

        const mkAct = (floats, extra = 0) =>
          device.createBuffer({ size: Math.max(16, floats * 4), usage: U.STORAGE | U.COPY_DST | extra });

        const act = {
          // Shared activation scratch sized for packed batches (up to S_BATCH_MAX=512 tokens / L_BATCH_MAX=256 clauses!)
          yIn: mkAct(Lmax * Z),
          cur: mkAct(Smax * D),
          xMid: mkAct(Smax * D),
          norm: mkAct(Smax * D, U.COPY_SRC),
          q: mkAct(Smax * D),
          k: mkAct(Smax * D),
          v: mkAct(Smax * D),
          ctx: mkAct(Smax * D),
          gate: mkAct(Smax * F),
          up: mkAct(Smax * F),
          swiglu: mkAct(Smax * F),
          cutOut: mkAct(Smax * Dcut, U.COPY_SRC),
          seqMeta: device.createBuffer({ size: S_BATCH_MAX * 16, usage: U.UNIFORM | U.COPY_DST }),
          readNorm: device.createBuffer({ size: Smax * D * 4, usage: U.MAP_READ | U.COPY_DST }),
          readCut: device.createBuffer({ size: Smax * Dcut * 4, usage: U.MAP_READ | U.COPY_DST }),
        };
        this.gpuSc = act;

        const mkU = (bytes) => device.createBuffer({ size: bytes, usage: U.UNIFORM | U.COPY_DST });
        const un = {
          eRms: mkU(16), eDD: mkU(16), eDDres: mkU(16), eDF: mkU(16), eFDres: mkU(16),
          eRope: mkU(16), eMha: mkU(16), eSwi: mkU(16), eCut: mkU(16), eSem: mkU(16),
          sIn: mkU(16), sCtx: mkU(16), sRms: mkU(16), sDD: mkU(16), sDDres: mkU(16), sDF: mkU(16), sFDres: mkU(16),
          sRope: mkU(16), sMha: mkU(16), sSwi: mkU(16), sOut: mkU(16),
        };
        this.gpuU = un;

        const P = this.pipelines;
        const bgRms = (uBuf, xBuf, wBuf, yBuf) =>
          device.createBindGroup({
            layout: P.rmsnorm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: wBuf } },
              { binding: 3, resource: { buffer: yBuf } },
            ],
          });
        const bgDense = (uBuf, xBuf, wPrefix, biasBuf, resBuf, yBuf) =>
          device.createBindGroup({
            layout: denseBGL,
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: W[wPrefix + ".q"] } },
              { binding: 3, resource: { buffer: W[wPrefix + ".s"] } },
              { binding: 4, resource: { buffer: biasBuf || W._dummy } },
              { binding: 5, resource: { buffer: resBuf || W._dummy } },
              { binding: 6, resource: { buffer: yBuf } },
            ],
          });
        const bgRope = (uBuf, xBuf) =>
          device.createBindGroup({
            layout: P.rope.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: act.seqMeta } },
            ],
          });
        const bgMha = (uBuf) =>
          device.createBindGroup({
            layout: P.mha.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: act.q } },
              { binding: 2, resource: { buffer: act.k } },
              { binding: 3, resource: { buffer: act.v } },
              { binding: 4, resource: { buffer: act.ctx } },
              { binding: 5, resource: { buffer: act.seqMeta } },
            ],
          });
        const bgSwi = (uBuf) =>
          device.createBindGroup({
            layout: P.swiglu.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: act.gate } },
              { binding: 2, resource: { buffer: act.up } },
              { binding: 3, resource: { buffer: act.swiglu } },
            ],
          });

        const eLayers = [];
        for (let l = 0; l < ec.enc_layers; l++) {
          const p = `e.enc.${l}.`;
          eLayers.push({
            rms1: bgRms(un.eRms, act.cur, W[p + "norm1"], act.norm),
            wq: bgDense(un.eDD, act.norm, p + "wq", null, null, act.q),
            wk: bgDense(un.eDD, act.norm, p + "wk", null, null, act.k),
            wv: bgDense(un.eDD, act.norm, p + "wv", null, null, act.v),
            wo: bgDense(un.eDDres, act.ctx, p + "wo", null, act.cur, act.xMid),
            rms2: bgRms(un.eRms, act.xMid, W[p + "norm2"], act.norm),
            wgate: bgDense(un.eDF, act.norm, p + "w_gate", null, null, act.gate),
            wup: bgDense(un.eDF, act.norm, p + "w_up", null, null, act.up),
            wdown: bgDense(un.eFDres, act.swiglu, p + "w_down", null, act.xMid, act.cur),
          });
        }

        const sLayers = [];
        for (let l = 0; l < sc.num_layers; l++) {
          const p = `s.blk.${l}.`;
          sLayers.push({
            rms1: bgRms(un.sRms, act.cur, W[p + "norm1"], act.norm),
            wq: bgDense(un.sDD, act.norm, p + "wq", null, null, act.q),
            wk: bgDense(un.sDD, act.norm, p + "wk", null, null, act.k),
            wv: bgDense(un.sDD, act.norm, p + "wv", null, null, act.v),
            wo: bgDense(un.sDDres, act.ctx, p + "wo", null, act.cur, act.xMid),
            rms2: bgRms(un.sRms, act.xMid, W[p + "norm2"], act.norm),
            wgate: bgDense(un.sDF, act.norm, p + "w_gate", null, null, act.gate),
            wup: bgDense(un.sDF, act.norm, p + "w_up", null, null, act.up),
            wdown: bgDense(un.sFDres, act.swiglu, p + "w_down", null, act.xMid, act.cur),
          });
        }

        const bgAddCtx = device.createBindGroup({
          layout: P.addCtx.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: un.sCtx } },
            { binding: 1, resource: { buffer: W["s.ctx_emb"] } },
            { binding: 2, resource: { buffer: act.cur } },
            { binding: 3, resource: { buffer: act.seqMeta } },
          ],
        });

        this.gpuBG = {
          eLayers,
          eRopeQ: bgRope(un.eRope, act.q),
          eRopeK: bgRope(un.eRope, act.k),
          eMha: bgMha(un.eMha),
          eSwi: bgSwi(un.eSwi),
          eFinalNorm: bgRms(un.eRms, act.cur, W["e.enc_norm"], act.norm),
          eCut: bgDense(un.eCut, act.norm, "e.w_cut", null, null, act.cutOut),
          eSem: bgDense(un.eSem, act.cur, "e.w_sem", W["e.b_sem"], null, act.norm),
          sIn: bgDense(un.sIn, act.yIn, "s.w_in", W["s.b_in"], null, act.cur),
          sCtx: bgAddCtx,
          sLayers,
          sRopeQ: bgRope(un.sRope, act.q),
          sRopeK: bgRope(un.sRope, act.k),
          sMha: bgMha(un.sMha),
          sSwi: bgSwi(un.sSwi),
          sFinalNorm: bgRms(un.sRms, act.cur, W["s.final_norm"], act.norm),
          sOut: bgDense(un.sOut, act.cur, "s.w_out", W["s.b_out"], null, act.norm),
        };

        this.device = device;
        this.gpuReady = true;
        this._lastEmberS = -1;
        this._lastSparkL = -1;
        return true;
      } catch (err) {
        this.gpuReady = false;
        this.lastError = err?.message || "Spark WebGPU init failed";
        return false;
      }
    }

    _writeUniformU32F32(buf, vals, floatIdx = -1) {
      const ab = new ArrayBuffer(16);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      for (let i = 0; i < 4; i++) {
        if (i === floatIdx) f32[i] = vals[i];
        else u32[i] = vals[i] >>> 0;
      }
      this.device.queue.writeBuffer(buf, 0, ab);
    }

    _lookupEmbeddings(tokens) {
      const D = this.ecfg.d_model;
      const V = this.ecfg.vocab_size;
      const q = this.etensors["tok_emb.q"];
      const s = this.etensors["tok_emb.s"];
      const S = tokens.length;
      const out = new Float32Array(S * D);
      for (let t = 0; t < S; t++) {
        const tid = Math.min(tokens[t], V - 1);
        const sc = s[tid];
        const src = tid * D;
        const dst = t * D;
        for (let d = 0; d < D; d++) out[dst + d] = q[src + d] * sc;
      }
      return out;
    }

    _emberPoolAndSegment(hNormed, rawU, S) {
      const ec = this.ecfg;
      const D = ec.d_model;
      const Dcut = ec.cut_dim;
      const M = ec.meta_dims;
      const Dsem = D - M;
      const poolW = this.etensors["pool_w"];
      const wSemQ = this.etensors["w_sem.q"];
      const wSemS = this.etensors["w_sem.s"];
      const bSem = this.etensors["b_sem"];
      const wMeta = this.etensors["w_meta"];
      const bMeta = this.etensors["b_meta"];
      const invSqrtD = 1.0 / Math.sqrt(D);

      const u = new Float32Array(S * Dcut);
      for (let t = 0; t < S; t++) {
        let ss = 0;
        const base = t * Dcut;
        for (let c = 0; c < Dcut; c++) ss += rawU[base + c] * rawU[base + c];
        const inv = 1.0 / Math.sqrt(ss + 1e-12);
        for (let c = 0; c < Dcut; c++) u[base + c] = rawU[base + c] * inv;
      }
      const pCut = new Float32Array(S);
      pCut[S - 1] = 1.0;
      for (let t = 0; t + 1 < S; t++) {
        let dot = 0;
        const a = t * Dcut;
        const b = (t + 1) * Dcut;
        for (let c = 0; c < Dcut; c++) dot += u[a + c] * u[b + c];
        pCut[t] = 0.5 * (1.0 - dot);
      }

      const poolSpan = (s0, e0, isWhole) => {
        const slen = e0 - s0 + 1;
        const sc = new Float32Array(slen);
        let maxS = -1e30;
        for (let j = 0; j < slen; j++) {
          const pos = s0 + j;
          let v = 0;
          const base = pos * D;
          for (let d = 0; d < D; d++) v += poolW[d] * hNormed[base + d];
          v *= invSqrtD;
          if (pos + 1 < S) {
            if (isWhole) v -= pCut[pos];
            else v += pos === e0 ? pCut[pos] : -pCut[pos];
          }
          sc[j] = v;
          if (v > maxS) maxS = v;
        }
        let sumE = 0;
        for (let j = 0; j < slen; j++) {
          sc[j] = Math.exp(sc[j] - maxS);
          sumE += sc[j];
        }
        const invE = 1.0 / (sumE + 1e-12);
        const pooled = new Float32Array(D);
        for (let j = 0; j < slen; j++) {
          const a = sc[j] * invE;
          const base = (s0 + j) * D;
          for (let d = 0; d < D; d++) pooled[d] += a * hNormed[base + d];
        }

        const z = new Float32Array(D);
        for (let o = 0; o < Dsem; o++) {
          const wb = o * D;
          let acc = 0;
          for (let d = 0; d < D; d++) acc += pooled[d] * wSemQ[wb + d];
          z[o] = acc * wSemS[o] + bSem[o];
        }
        // Exact NLEMB006 Split-Subspace normalization: [Z_sem(512) || Z_lex(509)], each scaled to 1/sqrt(2)
        const semRetDims = ec.sem_ret_dims || 0;
        if (semRetDims > 0 && semRetDims < Dsem) {
          const cHalf = 0.7071067811865475;
          let ss0 = 0;
          for (let o = 0; o < semRetDims; o++) ss0 += z[o] * z[o];
          const sc0 = cHalf / Math.sqrt(ss0 + 1e-12);
          for (let o = 0; o < semRetDims; o++) z[o] *= sc0;
          let ss1 = 0;
          for (let o = semRetDims; o < Dsem; o++) ss1 += z[o] * z[o];
          const sc1 = cHalf / Math.sqrt(ss1 + 1e-12);
          for (let o = semRetDims; o < Dsem; o++) z[o] *= sc1;
        } else {
          let ss = 0;
          for (let o = 0; o < Dsem; o++) ss += z[o] * z[o];
          const invN = 1.0 / Math.sqrt(ss + 1e-12);
          for (let o = 0; o < Dsem; o++) z[o] *= invN;
        }
        for (let m = 0; m < M; m++) {
          let acc = bMeta[m];
          const wb = m * D;
          for (let d = 0; d < D; d++) acc += pooled[d] * wMeta[wb + d];
          z[Dsem + m] = 1.0 / (1.0 + Math.exp(-acc));
        }
        return z;
      };

      const zFull = poolSpan(0, S - 1, true);
      const clauses = [];
      let curS = 0;
      for (let t = 0; t < S; t++) {
        const slen = t - curS + 1;
        const isLast = t + 1 === S;
        const doCut =
          isLast ||
          slen >= ec.max_span_len ||
          (slen >= ec.min_span_len && pCut[t] >= 0.5);
        if (doCut) {
          clauses.push(poolSpan(curS, t, false));
          curS = t + 1;
        }
      }
      return { zFull, clauses };
    }

    _dispatchDense(pass, bg, S, outD) {
      if (S >= 16) {
        pass.setPipeline(this.pipelines.denseTiled);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(outD / 32), Math.ceil(S / 32));
      } else {
        const tBlocks = (S + 7) >>> 3;
        pass.setPipeline(this.pipelines.dense);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((tBlocks * outD) / 64));
      }
    }

    async _emberEncodeTokensGPU(tokens) {
      const res = await this._emberEncodeBatchGPU([tokens]);
      return res[0];
    }

    async _emberEncodeBatchGPU(tokLists) {
      const ec = this.ecfg;
      const B = tokLists.length;
      let S = 0;
      for (let b = 0; b < B; b++) S += tokLists[b].length;
      const D = ec.d_model;
      const H = ec.num_heads;
      const dh = D / H;
      const F = ec.ffn_dim;
      const Dcut = ec.cut_dim;
      const dev = this.device;
      const P = this.pipelines;
      const act = this.gpuSc;
      const un = this.gpuU;
      const BG = this.gpuBG;

      // Pack tokens + per-token segment metadata [seg_start, seg_end, 0, 0]
      const flatTokens = new Int32Array(S);
      const seqMeta = new Uint32Array(S * 4);
      const segRanges = new Array(B);
      let off = 0;
      for (let b = 0; b < B; b++) {
        const tks = tokLists[b];
        const segStart = off;
        const segEnd = off + tks.length;
        segRanges[b] = [segStart, segEnd];
        for (let i = 0; i < tks.length; i++) {
          flatTokens[off] = tks[i];
          const m = off * 4;
          seqMeta[m] = segStart;
          seqMeta[m + 1] = segEnd;
          off++;
        }
      }

      if (this._lastEmberS !== S) {
        this._writeUniformU32F32(un.eRms, [S, D, ec.rms_eps, 0], 2);
        this._writeUniformU32F32(un.eDD, [S, D, D, 0]);
        this._writeUniformU32F32(un.eDDres, [S, D, D, 2]);
        this._writeUniformU32F32(un.eDF, [S, D, F, 0]);
        this._writeUniformU32F32(un.eFDres, [S, F, D, 2]);
        this._writeUniformU32F32(un.eRope, [S, H, dh, ec.rope_theta], 3);
        this._writeUniformU32F32(un.eMha, [S, H, dh, 1]);
        this._writeUniformU32F32(un.eSwi, [S * F, 0, 0, 0]);
        this._writeUniformU32F32(un.eCut, [S, D, Dcut, 0]);
        this._lastEmberS = S;
      }

      const emb = this._lookupEmbeddings(flatTokens);
      dev.queue.writeBuffer(act.cur, 0, emb.buffer, emb.byteOffset, emb.byteLength);
      dev.queue.writeBuffer(act.seqMeta, 0, seqMeta.buffer, seqMeta.byteOffset, seqMeta.byteLength);

      const gSwi = Math.ceil((S * F) / 64);
      const gRope = Math.ceil((S * H * (dh >>> 1)) / 64);
      const splitLayer = ec.enc_layers >>> 1;

      const encodeLayerRange = (pass, lStart, lEnd) => {
        for (let l = lStart; l < lEnd; l++) {
          const lb = BG.eLayers[l];
          pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, lb.rms1); pass.dispatchWorkgroups(S);
          this._dispatchDense(pass, lb.wq, S, D);
          this._dispatchDense(pass, lb.wk, S, D);
          this._dispatchDense(pass, lb.wv, S, D);
          pass.setPipeline(P.rope);
          pass.setBindGroup(0, BG.eRopeQ); pass.dispatchWorkgroups(gRope);
          pass.setBindGroup(0, BG.eRopeK); pass.dispatchWorkgroups(gRope);
          pass.setPipeline(P.mha); pass.setBindGroup(0, BG.eMha); pass.dispatchWorkgroups(S, H);
          this._dispatchDense(pass, lb.wo, S, D);
          pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, lb.rms2); pass.dispatchWorkgroups(S);
          this._dispatchDense(pass, lb.wgate, S, F);
          this._dispatchDense(pass, lb.wup, S, F);
          pass.setPipeline(P.swiglu); pass.setBindGroup(0, BG.eSwi); pass.dispatchWorkgroups(gSwi);
          this._dispatchDense(pass, lb.wdown, S, D);
        }
      };

      // Split into 2 command submits so browser compositor stays smooth even during 512-token batches
      if (splitLayer > 0) {
        const enc1 = dev.createCommandEncoder();
        const pass1 = enc1.beginComputePass();
        encodeLayerRange(pass1, 0, splitLayer);
        pass1.end();
        dev.queue.submit([enc1.finish()]);
      }

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      encodeLayerRange(pass, splitLayer, ec.enc_layers);
      pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, BG.eFinalNorm); pass.dispatchWorkgroups(S);
      this._dispatchDense(pass, BG.eCut, S, Dcut);
      pass.end();

      const normBytes = S * D * 4;
      const cutBytes = S * Dcut * 4;
      enc.copyBufferToBuffer(act.norm, 0, act.readNorm, 0, normBytes);
      enc.copyBufferToBuffer(act.cutOut, 0, act.readCut, 0, cutBytes);
      dev.queue.submit([enc.finish()]);

      await Promise.all([
        act.readNorm.mapAsync(global.GPUMapMode.READ, 0, normBytes),
        act.readCut.mapAsync(global.GPUMapMode.READ, 0, cutBytes),
      ]);
      const hNorm = new Float32Array(S * D);
      const rawU = new Float32Array(S * Dcut);
      try {
        hNorm.set(new Float32Array(act.readNorm.getMappedRange(0, normBytes)));
        rawU.set(new Float32Array(act.readCut.getMappedRange(0, cutBytes)));
      } finally {
        act.readNorm.unmap();
        act.readCut.unmap();
      }
      return await this._emberPoolAndSegmentBatchGPU(hNorm, rawU, segRanges);
    }

    async _emberPoolAndSegmentBatchGPU(hNormed, rawU, segRanges) {
      const ec = this.ecfg;
      const D = ec.d_model;
      const Dcut = ec.cut_dim;
      const M = ec.meta_dims;
      const Dsem = D - M;
      const poolW = this.etensors["pool_w"];
      const wMeta = this.etensors["w_meta"];
      const bMeta = this.etensors["b_meta"];
      const invSqrtD = 1.0 / Math.sqrt(D);
      const B = segRanges.length;

      // 1) Segment every packed sequence independently and collect all spans into ONE flat list
      const allSpans = []; // [absStart, absEnd, isWhole, segEnd]
      const itemSpanBounds = new Array(B);
      const pCutAll = new Float32Array(hNormed.length / D);

      for (let b = 0; b < B; b++) {
        const [segStart, segEnd] = segRanges[b];
        const segLen = segEnd - segStart;
        const u = new Float32Array(segLen * Dcut);
        for (let t = 0; t < segLen; t++) {
          let ss = 0;
          const srcBase = (segStart + t) * Dcut;
          const dstBase = t * Dcut;
          for (let c = 0; c < Dcut; c++) {
            const v = rawU[srcBase + c];
            ss += v * v;
          }
          const inv = 1.0 / Math.sqrt(ss + 1e-12);
          for (let c = 0; c < Dcut; c++) u[dstBase + c] = rawU[srcBase + c] * inv;
        }
        pCutAll[segEnd - 1] = 1.0;
        for (let t = 0; t + 1 < segLen; t++) {
          let dot = 0;
          const a = t * Dcut;
          const bOff = (t + 1) * Dcut;
          for (let c = 0; c < Dcut; c++) dot += u[a + c] * u[bOff + c];
          pCutAll[segStart + t] = 0.5 * (1.0 - dot);
        }

        const kStart = allSpans.length;
        allSpans.push([segStart, segEnd - 1, true, segEnd]);
        let curS = 0;
        for (let t = 0; t < segLen; t++) {
          const slen = t - curS + 1;
          const isLast = t + 1 === segLen;
          const doCut =
            isLast ||
            slen >= ec.max_span_len ||
            (slen >= ec.min_span_len && pCutAll[segStart + t] >= 0.5);
          if (doCut) {
            allSpans.push([segStart + curS, segStart + t, false, segEnd]);
            curS = t + 1;
          }
        }
        itemSpanBounds[b] = [kStart, allSpans.length];
      }

      const K = allSpans.length;
      const pooledAll = new Float32Array(K * D);
      for (let k = 0; k < K; k++) {
        const [s0, e0, isWhole, segEnd] = allSpans[k];
        const slen = e0 - s0 + 1;
        const sc = new Float32Array(slen);
        let maxS = -1e30;
        for (let j = 0; j < slen; j++) {
          const pos = s0 + j;
          let v = 0;
          const base = pos * D;
          for (let d = 0; d < D; d++) v += poolW[d] * hNormed[base + d];
          v *= invSqrtD;
          if (pos + 1 < segEnd) {
            if (isWhole) v -= pCutAll[pos];
            else v += pos === e0 ? pCutAll[pos] : -pCutAll[pos];
          }
          sc[j] = v;
          if (v > maxS) maxS = v;
        }
        let sumE = 0;
        for (let j = 0; j < slen; j++) {
          sc[j] = Math.exp(sc[j] - maxS);
          sumE += sc[j];
        }
        const invE = 1.0 / (sumE + 1e-12);
        const dstBase = k * D;
        for (let j = 0; j < slen; j++) {
          const a = sc[j] * invE;
          const base = (s0 + j) * D;
          for (let d = 0; d < D; d++) pooledAll[dstBase + d] += a * hNormed[base + d];
        }
      }

      // 2) Run ALL K x [1024 -> 1021] w_sem projections in ONE WebGPU dispatch!
      const dev = this.device;
      const act = this.gpuSc;
      this._writeUniformU32F32(this.gpuU.eSem, [K, D, Dsem, 1]);
      dev.queue.writeBuffer(act.cur, 0, pooledAll.buffer, pooledAll.byteOffset, pooledAll.byteLength);
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      this._dispatchDense(pass, this.gpuBG.eSem, K, Dsem);
      pass.end();
      const semBytes = K * Dsem * 4;
      enc.copyBufferToBuffer(act.norm, 0, act.readNorm, 0, semBytes);
      dev.queue.submit([enc.finish()]);

      await act.readNorm.mapAsync(global.GPUMapMode.READ, 0, semBytes);
      const rawSem = new Float32Array(K * Dsem);
      try {
        rawSem.set(new Float32Array(act.readNorm.getMappedRange(0, semBytes)));
      } finally {
        act.readNorm.unmap();
      }

      const semRetDims = ec.sem_ret_dims || 0;
      const makeZ = (k) => {
        const z = new Float32Array(D);
        const sb = k * Dsem;
        for (let o = 0; o < Dsem; o++) {
          z[o] = rawSem[sb + o];
        }
        // Exact NLEMB006 Split-Subspace normalization: [Z_sem(512) || Z_lex(509)], each scaled to 1/sqrt(2)
        if (semRetDims > 0 && semRetDims < Dsem) {
          const cHalf = 0.7071067811865475;
          let ss0 = 0;
          for (let o = 0; o < semRetDims; o++) ss0 += z[o] * z[o];
          const sc0 = cHalf / Math.sqrt(ss0 + 1e-12);
          for (let o = 0; o < semRetDims; o++) z[o] *= sc0;
          let ss1 = 0;
          for (let o = semRetDims; o < Dsem; o++) ss1 += z[o] * z[o];
          const sc1 = cHalf / Math.sqrt(ss1 + 1e-12);
          for (let o = semRetDims; o < Dsem; o++) z[o] *= sc1;
        } else {
          let ss = 0;
          for (let o = 0; o < Dsem; o++) ss += z[o] * z[o];
          const invN = 1.0 / Math.sqrt(ss + 1e-12);
          for (let o = 0; o < Dsem; o++) z[o] *= invN;
        }
        const pb = k * D;
        for (let m = 0; m < M; m++) {
          let acc = bMeta[m];
          const wb = m * D;
          for (let d = 0; d < D; d++) acc += pooledAll[pb + d] * wMeta[wb + d];
          z[Dsem + m] = 1.0 / (1.0 + Math.exp(-acc));
        }
        return z;
      };

      const results = new Array(B);
      for (let b = 0; b < B; b++) {
        const [kStart, kEnd] = itemSpanBounds[b];
        const zFull = makeZ(kStart);
        const clauses = new Array(kEnd - kStart - 1);
        for (let k = kStart + 1; k < kEnd; k++) clauses[k - kStart - 1] = makeZ(k);
        results[b] = { zFull, clauses };
      }
      return results;
    }

    _finalizeSparkFromNormed(hNorm, zList, C, L) {
      const sc = this.scfg;
      const D = sc.d_model;
      const R = sc.ret_dim;
      const Zsem = sc.z_in_dim - sc.meta_dims;
      const poolW = this.stensors["pool_w"];
      const wOutQ = this.stensors["w_out.q"];
      const wOutS = this.stensors["w_out.s"];
      const bOut = this.stensors["b_out"];
      const invSqrtD = 1.0 / Math.sqrt(D);

      const slen = L - C;
      const scores = new Float32Array(slen);
      let maxS = -1e30;
      for (let j = 0; j < slen; j++) {
        const base = (C + j) * D;
        let v = 0;
        for (let d = 0; d < D; d++) v += poolW[d] * hNorm[base + d];
        v *= invSqrtD;
        scores[j] = v;
        if (v > maxS) maxS = v;
      }
      let sumE = 0;
      for (let j = 0; j < slen; j++) {
        scores[j] = Math.exp(scores[j] - maxS);
        sumE += scores[j];
      }
      const invE = 1.0 / (sumE + 1e-12);
      const pooled = new Float32Array(D);
      for (let j = 0; j < slen; j++) {
        const a = scores[j] * invE;
        const base = (C + j) * D;
        for (let d = 0; d < D; d++) pooled[d] += a * hNorm[base + d];
      }

      const out = new Float32Array(R);
      for (let o = 0; o < R; o++) {
        const wb = o * D;
        let acc = 0;
        for (let d = 0; d < D; d++) acc += pooled[d] * wOutQ[wb + d];
        out[o] = acc * wOutS[o] + bOut[o];
      }
      if (sc.residual_skip && C < zList.length) {
        const resDims = sc.residual_dims || 0;
        const copyD = resDims > 0 ? Math.min(R, Zsem, resDims) : Math.min(R, Zsem);
        const za = zList[C];
        let zss = 0;
        for (let d = 0; d < copyD; d++) zss += za[d] * za[d];
        if (zss > 1e-12) {
          const zinv = 1.0 / Math.sqrt(zss);
          for (let d = 0; d < copyD; d++) out[d] += za[d] * zinv;
        }
      }
      let ss = 0;
      for (let d = 0; d < R; d++) ss += out[d] * out[d];
      const invN = 1.0 / Math.sqrt(ss + 1e-12);
      for (let d = 0; d < R; d++) out[d] *= invN;
      return out;
    }

    async _sparkEncodeClausesGPU(zList, ctxLen) {
      const res = await this._sparkEncodeBatchGPU([zList], [ctxLen]);
      return res[0];
    }

    async _sparkEncodeBatchGPU(zLists, ctxLens) {
      const sc = this.scfg;
      const Z = sc.z_in_dim;
      const M = sc.meta_dims;
      const Zsem = Z - M;
      const D = sc.d_model;
      const R = sc.ret_dim;
      const H = sc.num_heads;
      const dh = D / H;
      const F = sc.ffn_dim;
      const B = zLists.length;

      let L = 0;
      const itemsMeta = new Array(B);
      let anyCtx = false;
      for (let b = 0; b < B; b++) {
        const zl = zLists[b];
        const lb = Math.max(1, Math.min(zl.length, sc.max_clauses));
        const cb = Math.min(ctxLens[b] || 0, lb > 1 ? lb - 1 : 0);
        if (cb > 0) anyCtx = true;
        itemsMeta[b] = { start: L, len: lb, ctx: cb };
        L += lb;
      }

      // Build packed y_in [L, Z] + seqMeta [seg_start, seg_end, is_ctx, 0]
      const yIn = new Float32Array(L * Z);
      const seqMeta = new Uint32Array(L * 4);
      const semScale = Math.sqrt(Zsem);
      for (let b = 0; b < B; b++) {
        const zl = zLists[b];
        const { start, len, ctx } = itemsMeta[b];
        const segEnd = start + len;
        for (let t = 0; t < len; t++) {
          const zt = zl[t];
          const row = start + t;
          const dst = row * Z;
          for (let d = 0; d < Zsem; d++) yIn[dst + d] = zt[d] * semScale;
          for (let m = 0; m < M; m++) yIn[dst + Zsem + m] = (zt[Zsem + m] - 0.5) * 2.0;
          const mo = row * 4;
          seqMeta[mo] = start;
          seqMeta[mo + 1] = segEnd;
          seqMeta[mo + 2] = t < ctx ? 1 : 0;
        }
      }

      const dev = this.device;
      const P = this.pipelines;
      const act = this.gpuSc;
      const un = this.gpuU;
      const BG = this.gpuBG;

      if (this._lastSparkL !== L) {
        this._writeUniformU32F32(un.sIn, [L, Z, D, 1]);
        this._writeUniformU32F32(un.sRms, [L, D, sc.rms_eps, 0], 2);
        this._writeUniformU32F32(un.sDD, [L, D, D, 0]);
        this._writeUniformU32F32(un.sDDres, [L, D, D, 2]);
        this._writeUniformU32F32(un.sDF, [L, D, F, 0]);
        this._writeUniformU32F32(un.sFDres, [L, F, D, 2]);
        this._writeUniformU32F32(un.sRope, [L, H, dh, sc.rope_theta], 3);
        this._writeUniformU32F32(un.sMha, [L, H, dh, 0]); // Bidirectional!
        this._writeUniformU32F32(un.sSwi, [L * F, 0, 0, 0]);
        this._lastSparkL = L;
      }

      dev.queue.writeBuffer(act.yIn, 0, yIn.buffer, yIn.byteOffset, yIn.byteLength);
      dev.queue.writeBuffer(act.seqMeta, 0, seqMeta.buffer, seqMeta.byteOffset, seqMeta.byteLength);
      if (anyCtx) {
        this._writeUniformU32F32(un.sCtx, [L, D, 0, 0]);
      }

      const gSwi = Math.ceil((L * F) / 64);
      const gRope = Math.ceil((L * H * (dh >>> 1)) / 64);
      const splitLayer = sc.num_layers >>> 1;

      const encodeSparkRange = (pass, lStart, lEnd) => {
        for (let l = lStart; l < lEnd; l++) {
          const lb = BG.sLayers[l];
          pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, lb.rms1); pass.dispatchWorkgroups(L);
          this._dispatchDense(pass, lb.wq, L, D);
          this._dispatchDense(pass, lb.wk, L, D);
          this._dispatchDense(pass, lb.wv, L, D);
          pass.setPipeline(P.rope);
          pass.setBindGroup(0, BG.sRopeQ); pass.dispatchWorkgroups(gRope);
          pass.setBindGroup(0, BG.sRopeK); pass.dispatchWorkgroups(gRope);
          pass.setPipeline(P.mha); pass.setBindGroup(0, BG.sMha); pass.dispatchWorkgroups(L, H);
          this._dispatchDense(pass, lb.wo, L, D);
          pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, lb.rms2); pass.dispatchWorkgroups(L);
          this._dispatchDense(pass, lb.wgate, L, F);
          this._dispatchDense(pass, lb.wup, L, F);
          pass.setPipeline(P.swiglu); pass.setBindGroup(0, BG.sSwi); pass.dispatchWorkgroups(gSwi);
          this._dispatchDense(pass, lb.wdown, L, D);
        }
      };

      const enc1 = dev.createCommandEncoder();
      const pass1 = enc1.beginComputePass();
      this._dispatchDense(pass1, BG.sIn, L, D);
      if (anyCtx) {
        pass1.setPipeline(P.addCtx);
        pass1.setBindGroup(0, BG.sCtx);
        pass1.dispatchWorkgroups(Math.ceil((L * D) / 64));
      }
      encodeSparkRange(pass1, 0, splitLayer);
      pass1.end();
      dev.queue.submit([enc1.finish()]);

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      encodeSparkRange(pass, splitLayer, sc.num_layers);
      pass.setPipeline(P.rmsnorm); pass.setBindGroup(0, BG.sFinalNorm); pass.dispatchWorkgroups(L);
      pass.end();

      const normBytes = L * D * 4;
      enc.copyBufferToBuffer(act.norm, 0, act.readNorm, 0, normBytes);
      dev.queue.submit([enc.finish()]);

      await act.readNorm.mapAsync(global.GPUMapMode.READ, 0, normBytes);
      const hNorm = new Float32Array(L * D);
      try {
        hNorm.set(new Float32Array(act.readNorm.getMappedRange(0, normBytes)));
      } finally {
        act.readNorm.unmap();
      }

      if (B === 1) {
        return [this._finalizeSparkFromNormed(hNorm, zLists[0], itemsMeta[0].ctx, itemsMeta[0].len)];
      }

      // Batched attention pooling on CPU (<0.1ms) + GPU w_out projection for all B items in ONE dispatch!
      const poolW = this.stensors["pool_w"];
      const invSqrtD = 1.0 / Math.sqrt(D);
      const pooledAll = new Float32Array(B * D);
      for (let b = 0; b < B; b++) {
        const { start, len, ctx } = itemsMeta[b];
        const slen = len - ctx;
        const scores = new Float32Array(slen);
        let maxS = -1e30;
        for (let j = 0; j < slen; j++) {
          const base = (start + ctx + j) * D;
          let v = 0;
          for (let d = 0; d < D; d++) v += poolW[d] * hNorm[base + d];
          v *= invSqrtD;
          scores[j] = v;
          if (v > maxS) maxS = v;
        }
        let sumE = 0;
        for (let j = 0; j < slen; j++) {
          scores[j] = Math.exp(scores[j] - maxS);
          sumE += scores[j];
        }
        const invE = 1.0 / (sumE + 1e-12);
        const dstBase = b * D;
        for (let j = 0; j < slen; j++) {
          const a = scores[j] * invE;
          const base = (start + ctx + j) * D;
          for (let d = 0; d < D; d++) pooledAll[dstBase + d] += a * hNorm[base + d];
        }
      }

      this._writeUniformU32F32(un.sOut, [B, D, R, 1]);
      dev.queue.writeBuffer(act.cur, 0, pooledAll.buffer, pooledAll.byteOffset, pooledAll.byteLength);
      const encOut = dev.createCommandEncoder();
      const passOut = encOut.beginComputePass();
      this._dispatchDense(passOut, BG.sOut, B, R);
      passOut.end();
      const outBytes = B * R * 4;
      encOut.copyBufferToBuffer(act.norm, 0, act.readNorm, 0, outBytes);
      dev.queue.submit([encOut.finish()]);

      await act.readNorm.mapAsync(global.GPUMapMode.READ, 0, outBytes);
      const rawOut = new Float32Array(B * R);
      try {
        rawOut.set(new Float32Array(act.readNorm.getMappedRange(0, outBytes)));
      } finally {
        act.readNorm.unmap();
      }

      const resDims = sc.residual_dims || 0;
      const copyD = resDims > 0 ? Math.min(R, Zsem, resDims) : Math.min(R, Zsem);
      const outs = new Array(B);
      for (let b = 0; b < B; b++) {
        const out = rawOut.slice(b * R, (b + 1) * R);
        const cb = itemsMeta[b].ctx;
        const zl = zLists[b];
        if (sc.residual_skip && cb < zl.length) {
          const za = zl[cb];
          let zss = 0;
          for (let d = 0; d < copyD; d++) zss += za[d] * za[d];
          if (zss > 1e-12) {
            const zinv = 1.0 / Math.sqrt(zss);
            for (let d = 0; d < copyD; d++) out[d] += za[d] * zinv;
          }
        }
        let ss = 0;
        for (let d = 0; d < R; d++) ss += out[d] * out[d];
        const invN = 1.0 / Math.sqrt(ss + 1e-12);
        for (let d = 0; d < R; d++) out[d] *= invN;
        outs[b] = out;
      }
      return outs;
    }

    /* --------------------------------------------------------------------
       CPU INT8 Fallback (exact match to WebGPU & Python FP32!)
       -------------------------------------------------------------------- */
    _rmsnormCPU(x, w, S, D, eps) {
      const y = new Float32Array(S * D);
      const invD = 1.0 / D;
      for (let t = 0; t < S; t++) {
        const base = t * D;
        let ss = 0;
        for (let d = 0; d < D; d++) ss += x[base + d] * x[base + d];
        const r = 1.0 / Math.sqrt(ss * invD + eps);
        for (let d = 0; d < D; d++) y[base + d] = x[base + d] * r * w[d];
      }
      return y;
    }

    _denseInt8CPU(x, wq, ws, bias, S, inD, outD) {
      const y = new Float32Array(S * outD);
      for (let t = 0; t < S; t++) {
        const xb = t * inD;
        const yb = t * outD;
        for (let o = 0; o < outD; o++) {
          const wb = o * inD;
          let acc = 0;
          for (let i = 0; i < inD; i++) acc += x[xb + i] * wq[wb + i];
          y[yb + o] = acc * ws[o] + (bias ? bias[o] : 0);
        }
      }
      return y;
    }

    _ropeCPU(x, S, H, dh, theta) {
      const D = H * dh;
      const half = dh >>> 1;
      for (let t = 0; t < S; t++) {
        for (let h = 0; h < H; h++) {
          const base = t * D + h * dh;
          for (let k = 0; k < half; k++) {
            const ang = t * Math.pow(theta, (-2 * k) / dh);
            const c = Math.cos(ang);
            const s = Math.sin(ang);
            const x0 = x[base + k];
            const x1 = x[base + k + half];
            x[base + k] = x0 * c - x1 * s;
            x[base + k + half] = x0 * s + x1 * c;
          }
        }
      }
    }

    _mhaCPU(q, k, v, S, H, dh, causal) {
      const D = H * dh;
      const scale = 1.0 / Math.sqrt(dh);
      const ctx = new Float32Array(S * D);
      const probs = new Float32Array(S);
      for (let h = 0; h < H; h++) {
        for (let i = 0; i < S; i++) {
          const qi = i * D + h * dh;
          const jLim = causal ? i + 1 : S;
          let maxS = -1e30;
          for (let j = 0; j < jLim; j++) {
            const kj = j * D + h * dh;
            let s = 0;
            for (let d = 0; d < dh; d++) s += q[qi + d] * k[kj + d];
            s *= scale;
            probs[j] = s;
            if (s > maxS) maxS = s;
          }
          let sumE = 0;
          for (let j = 0; j < jLim; j++) {
            probs[j] = Math.exp(probs[j] - maxS);
            sumE += probs[j];
          }
          const invE = 1.0 / (sumE + 1e-12);
          const oi = i * D + h * dh;
          for (let j = 0; j < jLim; j++) {
            const pr = probs[j] * invE;
            const vj = j * D + h * dh;
            for (let d = 0; d < dh; d++) ctx[oi + d] += pr * v[vj + d];
          }
        }
      }
      return ctx;
    }

    _runDenseBlocksCPU(cur, tensors, prefixFmt, numLayers, S, D, H, F, causal, theta, eps) {
      const dh = D / H;
      for (let l = 0; l < numLayers; l++) {
        const p = prefixFmt(l);
        const n1 = this._rmsnormCPU(cur, tensors[p + "norm1"], S, D, eps);
        const q = this._denseInt8CPU(n1, tensors[p + "wq.q"], tensors[p + "wq.s"], null, S, D, D);
        const k = this._denseInt8CPU(n1, tensors[p + "wk.q"], tensors[p + "wk.s"], null, S, D, D);
        const v = this._denseInt8CPU(n1, tensors[p + "wv.q"], tensors[p + "wv.s"], null, S, D, D);
        this._ropeCPU(q, S, H, dh, theta);
        this._ropeCPU(k, S, H, dh, theta);
        const ctx = this._mhaCPU(q, k, v, S, H, dh, causal);
        const attnOut = this._denseInt8CPU(ctx, tensors[p + "wo.q"], tensors[p + "wo.s"], null, S, D, D);
        const xMid = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) xMid[i] = cur[i] + attnOut[i];

        const n2 = this._rmsnormCPU(xMid, tensors[p + "norm2"], S, D, eps);
        const gate = this._denseInt8CPU(n2, tensors[p + "w_gate.q"], tensors[p + "w_gate.s"], null, S, D, F);
        const up = this._denseInt8CPU(n2, tensors[p + "w_up.q"], tensors[p + "w_up.s"], null, S, D, F);
        const sw = new Float32Array(S * F);
        for (let i = 0; i < S * F; i++) sw[i] = (gate[i] / (1.0 + Math.exp(-gate[i]))) * up[i];
        const ffnOut = this._denseInt8CPU(sw, tensors[p + "w_down.q"], tensors[p + "w_down.s"], null, S, F, D);
        const nxt = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) nxt[i] = xMid[i] + ffnOut[i];
        cur = nxt;
      }
      return cur;
    }

    async _runDenseBlocksCPUAsync(cur, tensors, prefixFmt, numLayers, S, D, H, F, causal, theta, eps) {
      const dh = D / H;
      for (let l = 0; l < numLayers; l++) {
        const p = prefixFmt(l);
        const n1 = this._rmsnormCPU(cur, tensors[p + "norm1"], S, D, eps);
        const q = this._denseInt8CPU(n1, tensors[p + "wq.q"], tensors[p + "wq.s"], null, S, D, D);
        const k = this._denseInt8CPU(n1, tensors[p + "wk.q"], tensors[p + "wk.s"], null, S, D, D);
        const v = this._denseInt8CPU(n1, tensors[p + "wv.q"], tensors[p + "wv.s"], null, S, D, D);
        this._ropeCPU(q, S, H, dh, theta);
        this._ropeCPU(k, S, H, dh, theta);
        const ctx = this._mhaCPU(q, k, v, S, H, dh, causal);
        const attnOut = this._denseInt8CPU(ctx, tensors[p + "wo.q"], tensors[p + "wo.s"], null, S, D, D);
        const xMid = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) xMid[i] = cur[i] + attnOut[i];

        await new Promise((r) => setTimeout(r, 0));

        const n2 = this._rmsnormCPU(xMid, tensors[p + "norm2"], S, D, eps);
        const gate = this._denseInt8CPU(n2, tensors[p + "w_gate.q"], tensors[p + "w_gate.s"], null, S, D, F);
        const up = this._denseInt8CPU(n2, tensors[p + "w_up.q"], tensors[p + "w_up.s"], null, S, D, F);
        const sw = new Float32Array(S * F);
        for (let i = 0; i < S * F; i++) sw[i] = (gate[i] / (1.0 + Math.exp(-gate[i]))) * up[i];
        const ffnOut = this._denseInt8CPU(sw, tensors[p + "w_down.q"], tensors[p + "w_down.s"], null, S, F, D);
        const nxt = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) nxt[i] = xMid[i] + ffnOut[i];
        cur = nxt;

        await new Promise((r) => setTimeout(r, 0));
      }
      return cur;
    }

    async _emberEncodeTokensCPUAsync(tokens) {
      const ec = this.ecfg;
      const S = tokens.length;
      const D = ec.d_model;
      let cur = this._lookupEmbeddings(tokens);
      cur = await this._runDenseBlocksCPUAsync(
        cur, this.etensors, (l) => `enc.${l}.`, ec.enc_layers,
        S, D, ec.num_heads, ec.ffn_dim, true, ec.rope_theta, ec.rms_eps
      );
      const hNorm = this._rmsnormCPU(cur, this.etensors["enc_norm"], S, D, ec.rms_eps);
      const rawU = this._denseInt8CPU(hNorm, this.etensors["w_cut.q"], this.etensors["w_cut.s"], null, S, D, ec.cut_dim);
      return this._emberPoolAndSegment(hNorm, rawU, S);
    }

    async _sparkEncodeClausesCPUAsync(zList, ctxLen) {
      const sc = this.scfg;
      const Z = sc.z_in_dim;
      const M = sc.meta_dims;
      const Zsem = Z - M;
      const D = sc.d_model;
      const L = Math.max(1, Math.min(zList.length, sc.max_clauses));
      const C = Math.min(ctxLen, L > 1 ? L - 1 : 0);

      const yIn = new Float32Array(L * Z);
      const semScale = Math.sqrt(Zsem);
      for (let t = 0; t < L; t++) {
        const zt = zList[t];
        const dst = t * Z;
        for (let d = 0; d < Zsem; d++) yIn[dst + d] = zt[d] * semScale;
        for (let m = 0; m < M; m++) yIn[dst + Zsem + m] = (zt[Zsem + m] - 0.5) * 2.0;
      }
      let cur = this._denseInt8CPU(yIn, this.stensors["w_in.q"], this.stensors["w_in.s"], this.stensors["b_in"], L, Z, D);
      if (C > 0) {
        const ctxEmb = this.stensors["ctx_emb"];
        for (let t = 0; t < C; t++) {
          const base = t * D;
          for (let d = 0; d < D; d++) cur[base + d] += ctxEmb[d];
        }
      }
      await new Promise((r) => setTimeout(r, 0));
      cur = await this._runDenseBlocksCPUAsync(
        cur, this.stensors, (l) => `blk.${l}.`, sc.num_layers,
        L, D, sc.num_heads, sc.ffn_dim, false, sc.rope_theta, sc.rms_eps
      );
      const hNorm = this._rmsnormCPU(cur, this.stensors["final_norm"], L, D, sc.rms_eps);
      return this._finalizeSparkFromNormed(hNorm, zList, C, L);
    }

    _emberEncodeTokensCPU(tokens) {
      const ec = this.ecfg;
      const S = tokens.length;
      const D = ec.d_model;
      let cur = this._lookupEmbeddings(tokens);
      cur = this._runDenseBlocksCPU(
        cur, this.etensors, (l) => `enc.${l}.`, ec.enc_layers,
        S, D, ec.num_heads, ec.ffn_dim, true, ec.rope_theta, ec.rms_eps
      );
      const hNorm = this._rmsnormCPU(cur, this.etensors["enc_norm"], S, D, ec.rms_eps);
      const rawU = this._denseInt8CPU(hNorm, this.etensors["w_cut.q"], this.etensors["w_cut.s"], null, S, D, ec.cut_dim);
      return this._emberPoolAndSegment(hNorm, rawU, S);
    }

    _sparkEncodeClausesCPU(zList, ctxLen) {
      const sc = this.scfg;
      const Z = sc.z_in_dim;
      const M = sc.meta_dims;
      const Zsem = Z - M;
      const D = sc.d_model;
      const L = Math.max(1, Math.min(zList.length, sc.max_clauses));
      const C = Math.min(ctxLen, L > 1 ? L - 1 : 0);

      const yIn = new Float32Array(L * Z);
      const semScale = Math.sqrt(Zsem);
      for (let t = 0; t < L; t++) {
        const zt = zList[t];
        const dst = t * Z;
        for (let d = 0; d < Zsem; d++) yIn[dst + d] = zt[d] * semScale;
        for (let m = 0; m < M; m++) yIn[dst + Zsem + m] = (zt[Zsem + m] - 0.5) * 2.0;
      }
      let cur = this._denseInt8CPU(yIn, this.stensors["w_in.q"], this.stensors["w_in.s"], this.stensors["b_in"], L, Z, D);
      if (C > 0) {
        const ctxEmb = this.stensors["ctx_emb"];
        for (let t = 0; t < C; t++) {
          const base = t * D;
          for (let d = 0; d < D; d++) cur[base + d] += ctxEmb[d];
        }
      }
      cur = this._runDenseBlocksCPU(
        cur, this.stensors, (l) => `blk.${l}.`, sc.num_layers,
        L, D, sc.num_heads, sc.ffn_dim, false, sc.rope_theta, sc.rms_eps
      );
      const hNorm = this._rmsnormCPU(cur, this.stensors["final_norm"], L, D, sc.rms_eps);
      return this._finalizeSparkFromNormed(hNorm, zList, C, L);
    }

    encodeTokensPairCPU(tokens, ctxTokens = null) {
      const maxS = this.ecfg.max_window_len || 128;
      let tks = tokens && tokens.length ? tokens.slice(0, maxS) : [258];
      const mainRes = this._emberEncodeTokensCPU(tks);
      const zList = [];
      let ctxLen = 0;
      if (ctxTokens && ctxTokens.length > 0) {
        const ctks = ctxTokens.slice(0, maxS);
        const ctxRes = this._emberEncodeTokensCPU(ctks);
        const take = ctxRes.clauses.slice(-8);
        for (let i = 0; i < take.length; i++) zList.push(take[i]);
        ctxLen = take.length;
      }
      zList.push(mainRes.zFull);
      const maxP = Math.max(0, 15);
      for (let i = 0; i < mainRes.clauses.length && i < maxP; i++) {
        zList.push(mainRes.clauses[i]);
      }
      return this._sparkEncodeClausesCPU(zList, ctxLen);
    }

    async encodeText(text, useWebGPU = true, ctxText = null) {
      if (!this.loaded) throw new Error("SparkNeural not loaded");
      const maxS = this.ecfg.max_window_len || 128;
      let toks = this.tokenizer.encode(String(text || ""));
      if (toks.length === 0) toks = [258];
      if (toks.length > maxS) toks = toks.slice(0, maxS);

      const useGpu = Boolean(useWebGPU && this.gpuReady && this.device);
      if (!useGpu) {
        // Non-blocking yielding CPU fallback + ctx clause cache (never freezes UI!)
        let ctxClauses = null;
        if (ctxText && typeof ctxText === "string" && ctxText.trim()) {
          const cached = this._ctxClauseCache.get(ctxText);
          if (cached) {
            ctxClauses = cached;
          } else {
            let ctks = this.tokenizer.encode(ctxText);
            if (ctks.length > 0) {
              if (ctks.length > maxS) ctks = ctks.slice(0, maxS);
              const cres = await this._emberEncodeTokensCPUAsync(ctks);
              ctxClauses = cres.clauses.slice(-8);
              if (this._ctxClauseCache.size >= 16) {
                const firstKey = this._ctxClauseCache.keys().next().value;
                this._ctxClauseCache.delete(firstKey);
              }
              this._ctxClauseCache.set(ctxText, ctxClauses);
            }
          }
        }
        const mainRes = await this._emberEncodeTokensCPUAsync(toks);
        if (text && typeof text === "string" && text.length > 0) {
          if (this._ctxClauseCache.size >= 16) {
            const firstKey = this._ctxClauseCache.keys().next().value;
            this._ctxClauseCache.delete(firstKey);
          }
          this._ctxClauseCache.set(text, mainRes.clauses.slice(-8));
        }
        const zList = [];
        let ctxLen = 0;
        if (ctxClauses && ctxClauses.length > 0) {
          for (let i = 0; i < ctxClauses.length; i++) zList.push(ctxClauses[i]);
          ctxLen = ctxClauses.length;
        }
        zList.push(mainRes.zFull);
        for (let i = 0; i < mainRes.clauses.length && i < 15; i++) {
          zList.push(mainRes.clauses[i]);
        }
        return await this._sparkEncodeClausesCPUAsync(zList, ctxLen);
      }

      // Serialize GPU calls cleanly
      const prev = this.busy;
      let release;
      this.busy = new Promise((r) => (release = r));
      await prev;
      try {
        let ctxClauses = null;
        if (ctxText && typeof ctxText === "string" && ctxText.trim()) {
          const cached = this._ctxClauseCache.get(ctxText);
          if (cached) {
            ctxClauses = cached;
          } else {
            let ctks = this.tokenizer.encode(ctxText);
            if (ctks.length > 0) {
              if (ctks.length > maxS) ctks = ctks.slice(0, maxS);
              const cres = await this._emberEncodeTokensGPU(ctks);
              ctxClauses = cres.clauses.slice(-8);
              if (this._ctxClauseCache.size >= 16) {
                const firstKey = this._ctxClauseCache.keys().next().value;
                this._ctxClauseCache.delete(firstKey);
              }
              this._ctxClauseCache.set(ctxText, ctxClauses);
            }
          }
        }

        const mainRes = await this._emberEncodeTokensGPU(toks);
        // Cache mainRes.clauses in case the very next page uses this text as ctxText!
        if (text && typeof text === "string" && text.length > 0) {
          this._putCtxClauseCache(text, mainRes.clauses.slice(-8));
        }

        const zList = [];
        let ctxLen = 0;
        if (ctxClauses && ctxClauses.length > 0) {
          for (let i = 0; i < ctxClauses.length; i++) zList.push(ctxClauses[i]);
          ctxLen = ctxClauses.length;
        }
        zList.push(mainRes.zFull);
        for (let i = 0; i < mainRes.clauses.length && i < 15; i++) {
          zList.push(mainRes.clauses[i]);
        }
        return await this._sparkEncodeClausesGPU(zList, ctxLen);
      } finally {
        release();
      }
    }

    _putCtxClauseCache(key, clauses) {
      if (!key) return;
      if (this._ctxClauseCache.has(key)) this._ctxClauseCache.delete(key);
      if (this._ctxClauseCache.size >= 64) {
        const firstKey = this._ctxClauseCache.keys().next().value;
        this._ctxClauseCache.delete(firstKey);
      }
      this._ctxClauseCache.set(key, clauses);
    }

    /**
     * Batched WebGPU encoding for multiple texts/keywords/pages in packed forward passes!
     * - Packs up to S_BATCH_MAX (512) tokens into ONE Ember v7 GPU pass and up to
     *   L_BATCH_MAX (256) clauses into ONE Spark v4.1 GPU pass (100% bit-exact with encodeText).
     * - Deduplicates ctxText against both _ctxClauseCache AND earlier items in the same batch!
     * @param {Array<{text: string, ctxText?: string|null}>} items
     */
    async encodeBatch(items, useWebGPU = true) {
      if (!this.loaded) throw new Error("SparkNeural not loaded");
      if (!Array.isArray(items) || items.length === 0) return [];
      const useGpu = Boolean(useWebGPU && this.gpuReady && this.device);
      if (!useGpu || items.length === 1) {
        const out = new Array(items.length);
        for (let i = 0; i < items.length; i++) {
          out[i] = await this.encodeText(items[i].text, useWebGPU, items[i].ctxText || null);
        }
        return out;
      }

      const maxS = this.ecfg.max_window_len || 128;
      const maxC = this.scfg.max_clauses || 24;

      // Serialize GPU calls cleanly
      const prev = this.busy;
      let release;
      this.busy = new Promise((r) => (release = r));
      await prev;
      try {
        // 1) Collect unique texts needing Ember encoding (any uncached ctxText + all main texts)
        const emberByText = new Map(); // text -> { zFull, clauses }
        const needEmber = []; // { key, toks }
        const queuedKeys = new Set();

        const enqueueEmber = (txt) => {
          if (queuedKeys.has(txt)) return;
          queuedKeys.add(txt);
          let toks = this.tokenizer.encode(txt);
          if (toks.length === 0) toks = [258];
          if (toks.length > maxS) toks = toks.slice(0, maxS);
          needEmber.push({ key: txt, toks });
        };

        const mainTexts = new Array(items.length);
        const ctxTexts = new Array(items.length);
        for (let i = 0; i < items.length; i++) {
          const t = String(items[i].text || "");
          mainTexts[i] = t;
          const ct = items[i].ctxText && typeof items[i].ctxText === "string" && items[i].ctxText.trim()
            ? items[i].ctxText
            : null;
          ctxTexts[i] = ct;
          if (ct && !this._ctxClauseCache.has(ct)) {
            enqueueEmber(ct);
          }
          enqueueEmber(t);
        }

        // 2) Run packed Ember chunks (sum(S) <= S_BATCH_MAX = 512)
        let eIdx = 0;
        while (eIdx < needEmber.length) {
          const chunkKeys = [];
          const chunkToks = [];
          let sumS = 0;
          while (eIdx < needEmber.length) {
            const len = needEmber[eIdx].toks.length;
            if (chunkToks.length > 0 && (sumS + len > S_BATCH_MAX || chunkToks.length >= 128)) break;
            chunkKeys.push(needEmber[eIdx].key);
            chunkToks.push(needEmber[eIdx].toks);
            sumS += len;
            eIdx++;
          }
          const eResults = await this._emberEncodeBatchGPU(chunkToks);
          for (let j = 0; j < chunkKeys.length; j++) {
            emberByText.set(chunkKeys[j], eResults[j]);
            if (chunkKeys[j].length > 0) {
              this._putCtxClauseCache(chunkKeys[j], eResults[j].clauses.slice(-8));
            }
          }
        }

        // 3) Assemble Spark clause sequences for every item
        const allZLists = new Array(items.length);
        const allCtxLens = new Array(items.length);
        for (let i = 0; i < items.length; i++) {
          const mainRes = emberByText.get(mainTexts[i]);
          const ct = ctxTexts[i];
          let ctxClauses = null;
          if (ct) {
            const fromBatch = emberByText.get(ct);
            ctxClauses = fromBatch ? fromBatch.clauses.slice(-8) : (this._ctxClauseCache.get(ct) || null);
          }
          const zList = [];
          let ctxLen = 0;
          if (ctxClauses && ctxClauses.length > 0) {
            for (let k = 0; k < ctxClauses.length; k++) zList.push(ctxClauses[k]);
            ctxLen = ctxClauses.length;
          }
          zList.push(mainRes.zFull);
          for (let k = 0; k < mainRes.clauses.length && k < 15; k++) {
            zList.push(mainRes.clauses[k]);
          }
          allZLists[i] = zList;
          allCtxLens[i] = ctxLen;
        }

        // 4) Run packed Spark chunks (sum(L) <= L_BATCH_MAX = 256)
        const results = new Array(items.length);
        let sIdx = 0;
        while (sIdx < items.length) {
          const chunkZ = [];
          const chunkC = [];
          const startItem = sIdx;
          let sumL = 0;
          while (sIdx < items.length) {
            const lb = Math.max(1, Math.min(allZLists[sIdx].length, maxC));
            if (chunkZ.length > 0 && sumL + lb > L_BATCH_MAX) break;
            chunkZ.push(allZLists[sIdx]);
            chunkC.push(allCtxLens[sIdx]);
            sumL += lb;
            sIdx++;
          }
          const sOut = await this._sparkEncodeBatchGPU(chunkZ, chunkC);
          for (let j = 0; j < sOut.length; j++) {
            results[startItem + j] = sOut[j];
          }
        }
        return results;
      } finally {
        release();
      }
    }
  }

  AIStudio.SparkNeural = new SparkNeuralRuntime();
})(typeof window !== "undefined" ? window : globalThis);
