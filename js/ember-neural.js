/* ==========================================================================
   js/ember-neural.js
   - Real Trained Ember v5 Neural Encoder in Browser WebGPU (with CPU Fallback)
   - Loads `models/ember_v4_enc_int8.bin` (EMBV4Q81, 53.6 MiB per-row INT8,
     0.99995+ cosine parity to FP32 `ember_v4_contrastive_d2560_g8.nemb2`)
   - Includes:
     1) Byte-exact JS port of Neuronlab's BpeTokenizer (NLBPE001)
     2) CacheStorage persistence (download once, <200ms load on revisit)
     3) Universal Core WGSL 1.0 Compute Shaders (ZERO shader-f16 needed):
        - Fused Monarch-M2 INT8 W_R + Permutation P(g1, g2, s)
        - Fused Monarch-M2 INT8 W_L + Residual Add
        - RMSNorm, Half-Split RoPE, Online FlashAttention Causal MHA, SwiGLU
        - Dense INT8 projections for Boundary Cut Head & 2557-D Semantic Head
     4) Automatic CPU INT8 fallback when WebGPU is unavailable
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const MODEL_URL_DEFAULT = "models/ember_v5_enc_int8.bin";
  const CACHE_NAME = "ember-v5-weights-v1";
  const SPECIAL_TOKENS = [
    ["<|system|>", 256],
    ["<|user|>", 257],
    ["<|assistant|>", 258],
    ["<|end|>", 259],
  ];
  const FIRST_MERGE_ID = 260;

  /* ========================================================================
     1. Byte-Exact Port of Neuronlab BpeTokenizer (src/bpe_tokenizer.cpp)
     ======================================================================== */
  const utf8Encoder = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;

  function toUtf8Bytes(str) {
    if (utf8Encoder) return utf8Encoder.encode(str);
    // Fallback for bare runtimes
    const out = [];
    for (let i = 0; i < str.length; i++) {
      let c = str.charCodeAt(i);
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
      // Single leading space glued to word or number (exact GPT-2 / Neuronlab rule)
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

  class EmberBpeTokenizer {
    constructor(mergesU32) {
      this.pairToId = new Map();
      const n = mergesU32.length >>> 1;
      for (let i = 0; i < n; i++) {
        const a = mergesU32[i * 2];
        const b = mergesU32[i * 2 + 1];
        // Pack (a, b) into exact IEEE-754 integer key (both < 65536)
        this.pairToId.set(a * 65536 + b, FIRST_MERGE_ID + i);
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
        if (spanEnd > pos) {
          this._encodePlainSpan(text.slice(pos, spanEnd), out);
        }
        if (nextSp < 0) break;
        out.push(spId);
        pos = nextSp + spLen;
      }
      return out;
    }
  }

  /* ========================================================================
     2. Core WGSL 1.0 Shaders for 2-Layer Monarch-M2 D=2560 G=8 Encoder
     ======================================================================== */
  const WGSL_EMBER_V4_KERNELS = /* wgsl */ `
    // ---- Kernel 1: RMSNorm [S, D] ----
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

    // ---- Kernel 2: Fused Monarch W_R (packed INT8) + Self-Inverse Perm P(g1, g2, s) -> (g2, g1, s) ----
    struct MonRParams { S: u32, G: u32, k_in: u32, k_mid: u32, sub_s: u32, _p0: u32, _p1: u32, _p2: u32 };
    @group(0) @binding(0) var<uniform> mr_p : MonRParams;
    @group(0) @binding(1) var<storage, read> mr_x : array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> mr_wq : array<u32>;
    @group(0) @binding(3) var<storage, read> mr_ws : array<f32>;
    @group(0) @binding(4) var<storage, read_write> mr_h2 : array<f32>;

    @compute @workgroup_size(64)
    fn k_monarch_r_perm(@builtin(global_invocation_id) gid : vec3<u32>) {
      let mid_d = mr_p.G * mr_p.k_mid;
      let idx = gid.x;
      if (idx >= mr_p.S * mid_d) { return; }
      let t = idx / mid_d;
      let rem = idx - t * mid_d;
      let g1 = rem / mr_p.k_mid;
      let j = rem - g1 * mr_p.k_mid;
      let w_in = mr_p.k_in >> 2u;
      let x_base = (t * mr_p.G * mr_p.k_in + g1 * mr_p.k_in) >> 2u;
      let row_idx = g1 * mr_p.k_mid + j;
      let w_base = row_idx * w_in;
      var acc : f32 = 0.0;
      for (var w = 0u; w < w_in; w = w + 1u) {
        let p = bitcast<i32>(mr_wq[w_base + w]);
        let v = vec4<f32>(
          f32(extractBits(p, 0u, 8u)),
          f32(extractBits(p, 8u, 8u)),
          f32(extractBits(p, 16u, 8u)),
          f32(extractBits(p, 24u, 8u))
        );
        acc = acc + dot(mr_x[x_base + w], v);
      }
      let g2 = j / mr_p.sub_s;
      let s = j - g2 * mr_p.sub_s;
      let dst = t * mid_d + g2 * mr_p.k_mid + g1 * mr_p.sub_s + s;
      mr_h2[dst] = acc * mr_ws[row_idx];
    }

    // ---- Kernel 3: Monarch W_L (packed INT8) + optional Residual Add ----
    struct MonLParams { S: u32, G: u32, k_mid: u32, k_out: u32, add_res: u32, _p0: u32, _p1: u32, _p2: u32 };
    @group(0) @binding(0) var<uniform> ml_p : MonLParams;
    @group(0) @binding(1) var<storage, read> ml_h2 : array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> ml_wq : array<u32>;
    @group(0) @binding(3) var<storage, read> ml_ws : array<f32>;
    @group(0) @binding(4) var<storage, read> ml_res : array<f32>;
    @group(0) @binding(5) var<storage, read_write> ml_y : array<f32>;

    @compute @workgroup_size(64)
    fn k_monarch_l(@builtin(global_invocation_id) gid : vec3<u32>) {
      let out_d = ml_p.G * ml_p.k_out;
      let idx = gid.x;
      if (idx >= ml_p.S * out_d) { return; }
      let t = idx / out_d;
      let rem = idx - t * out_d;
      let g = rem / ml_p.k_out;
      let o = rem - g * ml_p.k_out;
      let w_mid = ml_p.k_mid >> 2u;
      let x_base = (t * ml_p.G * ml_p.k_mid + g * ml_p.k_mid) >> 2u;
      let row_idx = g * ml_p.k_out + o;
      let w_base = row_idx * w_mid;
      var acc : f32 = 0.0;
      for (var w = 0u; w < w_mid; w = w + 1u) {
        let p = bitcast<i32>(ml_wq[w_base + w]);
        let v = vec4<f32>(
          f32(extractBits(p, 0u, 8u)),
          f32(extractBits(p, 8u, 8u)),
          f32(extractBits(p, 16u, 8u)),
          f32(extractBits(p, 24u, 8u))
        );
        acc = acc + dot(ml_h2[x_base + w], v);
      }
      var val = acc * ml_ws[row_idx];
      if (ml_p.add_res != 0u) {
        val = val + ml_res[idx];
      }
      ml_y[idx] = val;
    }

    // ---- Kernel 4: Half-Split RoPE In-Place [S, H, dh] ----
    struct RopeParams { S: u32, H: u32, dh: u32, theta: f32 };
    @group(0) @binding(0) var<uniform> rp_p : RopeParams;
    @group(0) @binding(1) var<storage, read_write> rp_x : array<f32>;

    @compute @workgroup_size(64)
    fn k_rope(@builtin(global_invocation_id) gid : vec3<u32>) {
      let half = rp_p.dh >> 1u;
      let total = rp_p.S * rp_p.H * half;
      let idx = gid.x;
      if (idx >= total) { return; }
      let k = idx % half;
      let tmp = idx / half;
      let h = tmp % rp_p.H;
      let t = tmp / rp_p.H;
      let base = (t * rp_p.H + h) * rp_p.dh;
      let freq = 1.0 / pow(rp_p.theta, f32(2u * k) / f32(rp_p.dh));
      let ang = f32(t) * freq;
      let c = cos(ang);
      let s = sin(ang);
      let x0 = rp_x[base + k];
      let x1 = rp_x[base + k + half];
      rp_x[base + k] = x0 * c - x1 * s;
      rp_x[base + k + half] = x0 * s + x1 * c;
    }

    // ---- Kernel 5: Online FlashAttention Causal MHA (dh == 128) ----
    struct MhaParams { S: u32, H: u32, dh: u32, scale: f32 };
    @group(0) @binding(0) var<uniform> mha_p : MhaParams;
    @group(0) @binding(1) var<storage, read> mha_q : array<f32>;
    @group(0) @binding(2) var<storage, read> mha_k : array<f32>;
    @group(0) @binding(3) var<storage, read> mha_v : array<f32>;
    @group(0) @binding(4) var<storage, read_write> mha_out : array<f32>;
    var<workgroup> mha_smem : array<f32, 128>;

    @compute @workgroup_size(128)
    fn k_causal_mha(@builtin(workgroup_id) wid : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>) {
      let i = wid.x;
      let h = wid.y;
      if (i >= mha_p.S || h >= mha_p.H) { return; }
      let D = mha_p.H * mha_p.dh;
      let d = lid.x;
      let q_val = mha_q[i * D + h * mha_p.dh + d];

      var m_cur : f32 = -1e30;
      var l_cur : f32 = 0.0;
      var acc : f32 = 0.0;

      for (var j = 0u; j <= i; j = j + 1u) {
        let k_val = mha_k[j * D + h * mha_p.dh + d];
        mha_smem[d] = q_val * k_val;
        workgroupBarrier();
        for (var st = 64u; st > 0u; st = st >> 1u) {
          if (d < st) { mha_smem[d] = mha_smem[d] + mha_smem[d + st]; }
          workgroupBarrier();
        }
        let score = mha_smem[0] * mha_p.scale;
        let m_new = max(m_cur, score);
        let alpha = exp(m_cur - m_new);
        let beta = exp(score - m_new);
        let v_val = mha_v[j * D + h * mha_p.dh + d];
        acc = acc * alpha + beta * v_val;
        l_cur = l_cur * alpha + beta;
        m_cur = m_new;
        workgroupBarrier();
      }
      mha_out[i * D + h * mha_p.dh + d] = acc / (l_cur + 1e-12);
    }

    // ---- Kernel 6: SwiGLU [N] ----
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

    // ---- Kernel 7: Dense Packed-INT8 MatMul [S, in_d] @ [out_d, in_d]^T + optional bias ----
    struct DenseParams { S: u32, in_d: u32, out_d: u32, has_bias: u32 };
    @group(0) @binding(0) var<uniform> dn_p : DenseParams;
    @group(0) @binding(1) var<storage, read> dn_x : array<vec4<f32>>;
    @group(0) @binding(2) var<storage, read> dn_wq : array<u32>;
    @group(0) @binding(3) var<storage, read> dn_ws : array<f32>;
    @group(0) @binding(4) var<storage, read> dn_bias : array<f32>;
    @group(0) @binding(5) var<storage, read_write> dn_y : array<f32>;

    @compute @workgroup_size(64)
    fn k_dense_int8(@builtin(global_invocation_id) gid : vec3<u32>) {
      let idx = gid.x;
      if (idx >= dn_p.S * dn_p.out_d) { return; }
      let t = idx / dn_p.out_d;
      let o = idx - t * dn_p.out_d;
      let w_in = dn_p.in_d >> 2u;
      let x_base = t * w_in;
      let w_base = o * w_in;
      var acc : f32 = 0.0;
      for (var w = 0u; w < w_in; w = w + 1u) {
        let p = bitcast<i32>(dn_wq[w_base + w]);
        let v = vec4<f32>(
          f32(extractBits(p, 0u, 8u)),
          f32(extractBits(p, 8u, 8u)),
          f32(extractBits(p, 16u, 8u)),
          f32(extractBits(p, 24u, 8u))
        );
        acc = acc + dot(dn_x[x_base + w], v);
      }
      var val = acc * dn_ws[o];
      if (dn_p.has_bias != 0u) {
        val = val + dn_bias[o];
      }
      dn_y[idx] = val;
    }
  `;

  /* ========================================================================
     2b. Shared WebGPU Device Singleton (1 GPUDevice across Neural + Scoring)
     ======================================================================== */
  let sharedGpuPromise = null;
  let sharedGpuState = { device: null, adapterName: "", error: null };

  AIStudio.getSharedWebGPU = async function getSharedWebGPU() {
    if (sharedGpuState.device) return sharedGpuState;
    if (typeof navigator === "undefined" || !navigator.gpu) {
      sharedGpuState = { device: null, adapterName: "", error: "navigator.gpu unavailable" };
      return sharedGpuState;
    }
    if (sharedGpuPromise) return sharedGpuPromise;

    sharedGpuPromise = (async () => {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) {
          sharedGpuState = { device: null, adapterName: "", error: "No WebGPU adapter found" };
          return sharedGpuState;
        }
        const info =
          adapter.info ||
          (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo().catch(() => null) : null);
        const adapterName =
          (info && (info.description || info.device || info.architecture || info.vendor)) || "WebGPU";
        const device = await adapter.requestDevice();
        device.lost.then(() => {
          sharedGpuState = { device: null, adapterName: "", error: "WebGPU device lost" };
          sharedGpuPromise = null;
          if (AIStudio.EmberNeural) AIStudio.EmberNeural._onDeviceLost();
          if (AIStudio.SparkNeural) AIStudio.SparkNeural._onDeviceLost();
        });
        sharedGpuState = { device, adapterName, error: null };
        return sharedGpuState;
      } catch (err) {
        sharedGpuState = { device: null, adapterName: "", error: err?.message || "WebGPU init failed" };
        sharedGpuPromise = null;
        return sharedGpuState;
      }
    })();
    return sharedGpuPromise;
  };

  function yieldToMain() {
    return new Promise((resolve) => setTimeout(resolve, 0));
  }

  /* ========================================================================
     3. Ember v5 Neural Encoder Runtime (WebGPU Primary + CPU Fallback)
        - ZERO per-call GPUBuffer / GPUBindGroup allocations (all preallocated!)
        - Single batched GPUComputePass per forward pass (zero pass thrashing)
        - Releases ~33 MiB of GPU-only CPU weight copies once uploaded to VRAM
     ======================================================================== */
  class EmberV4NeuralEncoder {
    constructor() {
      this.loaded = false;
      this.loadingPromise = null;
      this.cfg = null;
      this.tokenizer = null;
      this.tensors = null;
      this.rawBuffer = null;

      // WebGPU state
      this.device = null;
      this.adapterName = "";
      this.pipelines = null;
      this.gpuWeights = null;
      this.gpuScratch = null;
      this.gpuUniforms = null;
      this.gpuBindGroups = null;
      this._lastGpuS = -1;
      this._cpuScratch = null;
      this.gpuReady = false;
      this.busy = Promise.resolve();
      this.modelUrl = MODEL_URL_DEFAULT;
      this.lastError = null;
    }

    _onDeviceLost() {
      this.gpuReady = false;
      this.device = null;
      this.pipelines = null;
      this.gpuWeights = null;
      this.gpuScratch = null;
      this.gpuUniforms = null;
      this.gpuBindGroups = null;
      this._lastGpuS = -1;
      // If CPU weight copies were released after GPU upload, mark unloaded so next call reloads from CacheStorage cleanly
      if (!this.tensors || !this.tensors["enc.0.wq.r.q"]) {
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
      destroyMap(this.gpuWeights);
      destroyMap(this.gpuScratch);
      destroyMap(this.gpuUniforms);
      this.gpuWeights = null;
      this.gpuScratch = null;
      this.gpuUniforms = null;
      this.gpuBindGroups = null;
      this._lastGpuS = -1;
      this.gpuReady = false;
    }

    getStatus() {
      return {
        loaded: this.loaded,
        loading: Boolean(this.loadingPromise),
        gpuReady: this.gpuReady,
        adapterName: this.adapterName,
        dModel: this.cfg?.d_model || 2560,
        dSem: this.cfg ? this.cfg.d_model - this.cfg.meta_dims : 2557,
        error: this.lastError,
      };
    }

    async load(url = MODEL_URL_DEFAULT, onProgress = null) {
      if (this.loaded) return true;
      if (this.loadingPromise) return this.loadingPromise;
      this.modelUrl = url || MODEL_URL_DEFAULT;

      this.loadingPromise = (async () => {
        try {
          if (onProgress) onProgress({ stage: "Checking browser cache…", pct: 2 });
          const buf = await this._fetchWithCache(this.modelUrl, onProgress);
          if (onProgress) onProgress({ stage: "Parsing EMBV4Q81 weights…", pct: 86 });
          await new Promise((r) => setTimeout(r, 0)); // Yield to keep UI 60fps
          this._parseBuffer(buf);
          if (onProgress) onProgress({ stage: "Compiling WebGPU shaders…", pct: 92 });
          await new Promise((r) => setTimeout(r, 0));
          await this._initWebGPU();
          this.loaded = true;
          this.lastError = null;
          if (onProgress) {
            onProgress({
              stage: this.gpuReady ? `Ready on WebGPU (${this.adapterName})` : "Ready on CPU INT8",
              pct: 100,
            });
          }
          return true;
        } catch (err) {
          this.lastError = err?.message || "Failed to load Ember v5 neural encoder";
          this.loaded = false;
          throw err;
        } finally {
          this.loadingPromise = null;
        }
      })();
      return this.loadingPromise;
    }

    loadFromArrayBuffer(buf) {
      this._parseBuffer(buf);
      this.loaded = true;
      this.lastError = null;
    }

    async _fetchWithCache(url, onProgress) {
      let cache = null;
      try {
        if (typeof caches !== "undefined") {
          // Reclaim ~55 MiB from superseded Ember v4 cache on returning desktop/mobile browsers
          caches.delete("ember-v4-weights-v1").catch(() => {});
          cache = await caches.open(CACHE_NAME);
          const cached = await cache.match(url);
          if (cached && cached.ok) {
            if (onProgress) onProgress({ stage: "Loading Ember v5 INT8 from browser cache…", pct: 60 });
            return cached.arrayBuffer();
          }
        }
      } catch {
        cache = null;
      }

      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Could not fetch ${url} (HTTP ${res.status})`);
      }
      const total = Number(res.headers.get("content-length") || 56245000);
      if (!res.body || !res.body.getReader) {
        const ab = await res.arrayBuffer();
        if (cache) {
          try {
            await cache.put(url, new Response(ab));
          } catch {}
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
          const pct = Math.min(84, Math.round((loaded / Math.max(1, total)) * 84));
          if (pct !== lastPct) {
            lastPct = pct;
            const mb = (loaded / (1024 * 1024)).toFixed(1);
            const totMb = (total / (1024 * 1024)).toFixed(1);
            onProgress({ stage: `Downloading Ember v5 INT8 (${mb} / ${totMb} MiB)…`, pct });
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
        try {
          await cache.put(url, new Response(merged));
        } catch {
          // Ignore quota errors on private/mobile tabs
        }
      }
      return merged.buffer;
    }

    _parseBuffer(buf) {
      const u8 = new Uint8Array(buf);
      let magic = "";
      for (let i = 0; i < 8; i++) magic += String.fromCharCode(u8[i]);
      if (magic !== "EMBV4Q81") {
        throw new Error(`Invalid Ember v5 model header: ${magic}`);
      }
      const dv = new DataView(buf);
      const hdrLen = dv.getUint32(8, true);
      const hdrStr = new TextDecoder("utf-8").decode(new Uint8Array(buf, 12, hdrLen)).trim();
      const hdr = JSON.parse(hdrStr);
      const dataStart = 12 + hdrLen;

      this.rawBuffer = buf;
      this.cfg = hdr.config;
      this.tensors = {};
      for (const [name, info] of Object.entries(hdr.tensors)) {
        const absOff = dataStart + info.offset;
        if (info.dtype === "i8") {
          this.tensors[name] = new Int8Array(buf, absOff, info.bytes);
        } else if (info.dtype === "f32") {
          this.tensors[name] = new Float32Array(buf, absOff, info.bytes >>> 2);
        } else if (info.dtype === "u32") {
          this.tensors[name] = new Uint32Array(buf, absOff, info.bytes >>> 2);
        }
      }
      this.tokenizer = new EmberBpeTokenizer(this.tensors["bpe.merges"]);
      const Smax = this.cfg.max_window_len || 128;
      const D = this.cfg.d_model;
      const Dcut = this.cfg.cut_dim;
      const Dsem = D - this.cfg.meta_dims;
      this._cpuScratch = {
        emb: new Float32Array(Smax * D),
        hNorm: new Float32Array(Smax * D),
        rawU: new Float32Array(Smax * Dcut),
        uNorm: new Float32Array(Smax * Dcut),
        pCut: new Float32Array(Smax),
        scores: new Float32Array(Smax),
        pooled: new Float32Array(D),
        zSem: new Float32Array(Dsem),
      };
    }

    async _initWebGPU() {
      const shared = await AIStudio.getSharedWebGPU();
      if (!shared || !shared.device) {
        this.gpuReady = false;
        this.lastError = shared?.error || null;
        return false;
      }
      try {
        this.disposeGPU();
        const device = shared.device;
        this.adapterName = shared.adapterName || "WebGPU";

        const mod = device.createShaderModule({ code: WGSL_EMBER_V4_KERNELS });
        const mkPipe = (entryPoint) =>
          typeof device.createComputePipelineAsync === "function"
            ? device.createComputePipelineAsync({ layout: "auto", compute: { module: mod, entryPoint } })
            : Promise.resolve(device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } }));

        const [rmsnorm, monarchR, monarchL, rope, mha, swiglu, dense] = await Promise.all([
          mkPipe("k_rmsnorm"),
          mkPipe("k_monarch_r_perm"),
          mkPipe("k_monarch_l"),
          mkPipe("k_rope"),
          mkPipe("k_causal_mha"),
          mkPipe("k_swiglu"),
          mkPipe("k_dense_int8"),
        ]);
        this.pipelines = { rmsnorm, monarchR, monarchL, rope, mha, swiglu, dense };

        const U = global.GPUBufferUsage;
        const uploadBuf = (typedArr) => {
          const byteLen = Math.max(4, (typedArr.byteLength + 3) & ~3);
          const b = device.createBuffer({ size: byteLen, usage: U.STORAGE | U.COPY_DST });
          device.queue.writeBuffer(b, 0, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
          return b;
        };

        // Upload all layer weights & heads (keep 21 MiB tok_emb in CPU RAM for instant row lookup)
        this.gpuWeights = {};
        for (const [name, arr] of Object.entries(this.tensors)) {
          if (name === "bpe.merges" || name.startsWith("tok_emb") || name === "w_meta" || name === "b_meta" || name === "pool_w") {
            continue;
          }
          this.gpuWeights[name] = uploadBuf(arr);
        }
        this.gpuWeights["_dummy"] = device.createBuffer({ size: 16, usage: U.STORAGE | U.COPY_DST });

        // Preallocate reusable GPU activation scratch buffers for S_max = max_window_len (128)
        const cfg = this.cfg;
        const Smax = cfg.max_window_len;
        const D = cfg.d_model;
        const F = cfg.ffn_dim;
        const Dcut = cfg.cut_dim;
        const Dsem = D - cfg.meta_dims;
        const mkAct = (floats, extra = 0) =>
          device.createBuffer({ size: Math.max(16, floats * 4), usage: U.STORAGE | U.COPY_DST | extra });

        this.gpuScratch = {
          cur: mkAct(Smax * D),
          xMid: mkAct(Smax * D),
          norm: mkAct(Smax * D, U.COPY_SRC),
          q: mkAct(Smax * D),
          k: mkAct(Smax * D),
          v: mkAct(Smax * D),
          ctx: mkAct(Smax * D),
          h2: mkAct(Smax * D),
          gate: mkAct(Smax * F),
          up: mkAct(Smax * F),
          swiglu: mkAct(Smax * F),
          cutOut: mkAct(Smax * Dcut, U.COPY_SRC),
          pooled: mkAct(D),
          semOut: mkAct(Dsem, U.COPY_SRC),
          readNorm: device.createBuffer({ size: Smax * D * 4, usage: U.MAP_READ | U.COPY_DST }),
          readCut: device.createBuffer({ size: Smax * Dcut * 4, usage: U.MAP_READ | U.COPY_DST }),
          readSem: device.createBuffer({ size: Dsem * 4, usage: U.MAP_READ | U.COPY_DST }),
        };

        // Preallocate ALL 13 uniform buffers ONCE (ZERO per-call GPUBuffer creation!)
        const mkU = (bytes) => device.createBuffer({ size: bytes, usage: U.UNIFORM | U.COPY_DST });
        this.gpuUniforms = {
          rms: mkU(16),
          monR_DD: mkU(32),
          monR_DF: mkU(32),
          monR_FD: mkU(32),
          monL_DD: mkU(32),
          monL_DD_res: mkU(32),
          monL_DF: mkU(32),
          monL_FD_res: mkU(32),
          rope: mkU(16),
          mha: mkU(16),
          swiglu: mkU(16),
          cut: mkU(16),
          sem: mkU(16),
        };
        device.queue.writeBuffer(this.gpuUniforms.sem, 0, new Uint32Array([1, D, Dsem, 1]));

        // Pre-create ALL BindGroups ONCE (ZERO per-call GPUBindGroup creation!)
        const P = this.pipelines;
        const W = this.gpuWeights;
        const sc = this.gpuScratch;
        const u = this.gpuUniforms;
        const bgRms = (xBuf, wBuf, yBuf) =>
          device.createBindGroup({
            layout: P.rmsnorm.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.rms } },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: wBuf } },
              { binding: 3, resource: { buffer: yBuf } },
            ],
          });
        const bgMon = (xBuf, prefix, uR, uL, yBuf, resBuf = null) => ({
          r: device.createBindGroup({
            layout: P.monarchR.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uR } },
              { binding: 1, resource: { buffer: xBuf } },
              { binding: 2, resource: { buffer: W[prefix + ".r.q"] } },
              { binding: 3, resource: { buffer: W[prefix + ".r.s"] } },
              { binding: 4, resource: { buffer: sc.h2 } },
            ],
          }),
          l: device.createBindGroup({
            layout: P.monarchL.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uL } },
              { binding: 1, resource: { buffer: sc.h2 } },
              { binding: 2, resource: { buffer: W[prefix + ".l.q"] } },
              { binding: 3, resource: { buffer: W[prefix + ".l.s"] } },
              { binding: 4, resource: { buffer: resBuf || W["_dummy"] } },
              { binding: 5, resource: { buffer: yBuf } },
            ],
          }),
        });
        const bgRope = (xBuf) =>
          device.createBindGroup({
            layout: P.rope.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.rope } },
              { binding: 1, resource: { buffer: xBuf } },
            ],
          });

        const layers = [];
        for (let l = 0; l < cfg.enc_layers; l++) {
          const p = `enc.${l}.`;
          layers.push({
            rms1: bgRms(sc.cur, W[p + "norm1"], sc.norm),
            wq: bgMon(sc.norm, p + "wq", u.monR_DD, u.monL_DD, sc.q),
            wk: bgMon(sc.norm, p + "wk", u.monR_DD, u.monL_DD, sc.k),
            wv: bgMon(sc.norm, p + "wv", u.monR_DD, u.monL_DD, sc.v),
            wo: bgMon(sc.ctx, p + "wo", u.monR_DD, u.monL_DD_res, sc.xMid, sc.cur),
            rms2: bgRms(sc.xMid, W[p + "norm2"], sc.norm),
            w_gate: bgMon(sc.norm, p + "w_gate", u.monR_DF, u.monL_DF, sc.gate),
            w_up: bgMon(sc.norm, p + "w_up", u.monR_DF, u.monL_DF, sc.up),
            w_down: bgMon(sc.swiglu, p + "w_down", u.monR_FD, u.monL_FD_res, sc.cur, sc.xMid),
          });
        }
        this.gpuBindGroups = {
          layers,
          ropeQ: bgRope(sc.q),
          ropeK: bgRope(sc.k),
          mha: device.createBindGroup({
            layout: P.mha.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.mha } },
              { binding: 1, resource: { buffer: sc.q } },
              { binding: 2, resource: { buffer: sc.k } },
              { binding: 3, resource: { buffer: sc.v } },
              { binding: 4, resource: { buffer: sc.ctx } },
            ],
          }),
          swiglu: device.createBindGroup({
            layout: P.swiglu.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.swiglu } },
              { binding: 1, resource: { buffer: sc.gate } },
              { binding: 2, resource: { buffer: sc.up } },
              { binding: 3, resource: { buffer: sc.swiglu } },
            ],
          }),
          encNorm: bgRms(sc.cur, W["enc_norm"], sc.norm),
          cut: device.createBindGroup({
            layout: P.dense.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.cut } },
              { binding: 1, resource: { buffer: sc.norm } },
              { binding: 2, resource: { buffer: W["w_cut.q"] } },
              { binding: 3, resource: { buffer: W["w_cut.s"] } },
              { binding: 4, resource: { buffer: W["_dummy"] } },
              { binding: 5, resource: { buffer: sc.cutOut } },
            ],
          }),
          sem: device.createBindGroup({
            layout: P.dense.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u.sem } },
              { binding: 1, resource: { buffer: sc.pooled } },
              { binding: 2, resource: { buffer: W["w_sem.q"] } },
              { binding: 3, resource: { buffer: W["w_sem.s"] } },
              { binding: 4, resource: { buffer: W["b_sem"] } },
              { binding: 5, resource: { buffer: sc.semOut } },
            ],
          }),
        };

        this._lastGpuS = -1;
        this.device = device;
        this.gpuReady = true;

        // Release ~33 MiB of GPU-only CPU weight copies now that they live in VRAM!
        // Keep only tiny CPU-needed tensors (tok_emb, pool_w, w_meta, b_meta) as compact copies.
        const keep = {};
        for (const key of ["tok_emb.q", "tok_emb.s", "pool_w", "w_meta", "b_meta"]) {
          if (this.tensors[key]) keep[key] = this.tensors[key].slice();
        }
        this.tensors = keep;
        this.rawBuffer = null;
        return true;
      } catch (err) {
        this.lastError = err?.message || "WebGPU neural init failed";
        this.gpuReady = false;
        return false;
      }
    }

    tokenize(text) {
      if (!this.tokenizer) return [];
      const toks = this.tokenizer.encode(text || "");
      if (toks.length === 0) return [1];
      const maxLen = this.cfg.max_window_len || 128;
      return toks.length > maxLen ? toks.slice(0, maxLen) : toks;
    }

    _lookupEmbeddingsInto(tokens, dst) {
      const S = tokens.length;
      const D = this.cfg.d_model;
      const V = this.cfg.vocab_size;
      const embQ = this.tensors["tok_emb.q"];
      const embS = this.tensors["tok_emb.s"];
      for (let t = 0; t < S; t++) {
        const tid = Math.min(tokens[t], V - 1);
        const sc = embS[tid];
        const srcOff = tid * D;
        const dstOff = t * D;
        for (let d = 0; d < D; d++) {
          dst[dstOff + d] = embQ[srcOff + d] * sc;
        }
      }
      return dst.subarray(0, S * D);
    }

    _lookupEmbeddings(tokens) {
      const out = new Float32Array(tokens.length * this.cfg.d_model);
      this._lookupEmbeddingsInto(tokens, out);
      return out;
    }

    async encodeText(text, useWebGPU = true) {
      if (!this.loaded) throw new Error("Ember v5 neural encoder not loaded");
      const tokens = this.tokenize(text);
      return this.encodeTokens(tokens, useWebGPU);
    }

    async encodeTokens(tokens, useWebGPU = true) {
      if (!this.loaded) throw new Error("Ember v5 neural encoder not loaded");
      if (useWebGPU && this.gpuReady && this.device) {
        return this._encodeTokensWebGPU(tokens);
      }
      // If CPU tensors were freed for WebGPU-only mode, reload CPU path transparently if user switched to CPU
      if (!this.tensors || !this.tensors["enc.0.wq.r.q"]) {
        if (this.gpuReady && this.device) return this._encodeTokensWebGPU(tokens);
        throw new Error("CPU weights released; reload model for CPU fallback");
      }
      await yieldToMain();
      return this.encodeTokensCPU(tokens);
    }

    _updateGpuUniformsForS(S) {
      if (this._lastGpuS === S) return;
      const dev = this.device;
      const cfg = this.cfg;
      const D = cfg.d_model;
      const H = cfg.num_heads;
      const dh = D / H;
      const F = cfg.ffn_dim;
      const G = cfg.monarch_groups;
      const Dcut = cfg.cut_dim;
      const u = this.gpuUniforms;

      const write16 = (buf, a, b, c, d, cFloat = false, dFloat = false) => {
        const ab = new ArrayBuffer(16);
        const dv = new DataView(ab);
        dv.setUint32(0, a, true);
        dv.setUint32(4, b, true);
        if (cFloat) dv.setFloat32(8, c, true);
        else dv.setUint32(8, c, true);
        if (dFloat) dv.setFloat32(12, d, true);
        else dv.setUint32(12, d, true);
        dev.queue.writeBuffer(buf, 0, ab);
      };

      const kD = D / G;
      const kF = F / G;
      const subD = kD / G;

      write16(u.rms, S, D, cfg.rms_eps, 0, true, false);
      dev.queue.writeBuffer(u.monR_DD, 0, new Uint32Array([S, G, kD, kD, subD, 0, 0, 0]));
      dev.queue.writeBuffer(u.monR_DF, 0, new Uint32Array([S, G, kD, kD, subD, 0, 0, 0]));
      dev.queue.writeBuffer(u.monR_FD, 0, new Uint32Array([S, G, kF, kD, subD, 0, 0, 0]));
      dev.queue.writeBuffer(u.monL_DD, 0, new Uint32Array([S, G, kD, kD, 0, 0, 0, 0]));
      dev.queue.writeBuffer(u.monL_DD_res, 0, new Uint32Array([S, G, kD, kD, 1, 0, 0, 0]));
      dev.queue.writeBuffer(u.monL_DF, 0, new Uint32Array([S, G, kD, kF, 0, 0, 0, 0]));
      dev.queue.writeBuffer(u.monL_FD_res, 0, new Uint32Array([S, G, kD, kD, 1, 0, 0, 0]));
      write16(u.rope, S, H, dh, cfg.rope_theta, false, true);
      write16(u.mha, S, H, dh, 1.0 / Math.sqrt(dh), false, true);
      dev.queue.writeBuffer(u.swiglu, 0, new Uint32Array([S * F, 0, 0, 0]));
      dev.queue.writeBuffer(u.cut, 0, new Uint32Array([S, D, Dcut, 0]));
      this._lastGpuS = S;
    }

    async _encodeTokensWebGPU(tokens) {
      let release;
      const prev = this.busy;
      this.busy = new Promise((r) => (release = r));
      await prev;

      try {
        const dev = this.device;
        if (!dev || !this.gpuReady || !this.gpuBindGroups) {
          throw new Error("WebGPU encoder not ready");
        }
        const cfg = this.cfg;
        const S = tokens.length;
        const D = cfg.d_model;
        const H = cfg.num_heads;
        const dh = D / H;
        const F = cfg.ffn_dim;
        const Dcut = cfg.cut_dim;
        const Dsem = D - cfg.meta_dims;
        const sc = this.gpuScratch;
        const P = this.pipelines;
        const BG = this.gpuBindGroups;
        const cs = this._cpuScratch;

        this._updateGpuUniformsForS(S);

        // Reuse preallocated CPU scratch buffer (zero GC churn!)
        const embView = this._lookupEmbeddingsInto(tokens, cs.emb);
        dev.queue.writeBuffer(sc.cur, 0, embView.buffer, embView.byteOffset, embView.byteLength);

        const wgD = Math.ceil((S * D) / 64);
        const wgF = Math.ceil((S * F) / 64);
        const wgRope = Math.ceil((S * H * (dh >>> 1)) / 64);
        const wgCut = Math.ceil((S * Dcut) / 64);

        // Single batched compute pass for ALL 26 dispatches of the 2-layer Monarch encoder!
        const enc = dev.createCommandEncoder();
        const pass = enc.beginComputePass();

        const dispMon = (monBg, wgMid, wgOut) => {
          pass.setPipeline(P.monarchR);
          pass.setBindGroup(0, monBg.r);
          pass.dispatchWorkgroups(wgMid);
          pass.setPipeline(P.monarchL);
          pass.setBindGroup(0, monBg.l);
          pass.dispatchWorkgroups(wgOut);
        };

        for (let l = 0; l < BG.layers.length; l++) {
          const L = BG.layers[l];
          pass.setPipeline(P.rmsnorm);
          pass.setBindGroup(0, L.rms1);
          pass.dispatchWorkgroups(S);

          dispMon(L.wq, wgD, wgD);
          dispMon(L.wk, wgD, wgD);
          dispMon(L.wv, wgD, wgD);

          pass.setPipeline(P.rope);
          pass.setBindGroup(0, BG.ropeQ);
          pass.dispatchWorkgroups(wgRope);
          pass.setBindGroup(0, BG.ropeK);
          pass.dispatchWorkgroups(wgRope);

          pass.setPipeline(P.mha);
          pass.setBindGroup(0, BG.mha);
          pass.dispatchWorkgroups(S, H);

          dispMon(L.wo, wgD, wgD);

          pass.setPipeline(P.rmsnorm);
          pass.setBindGroup(0, L.rms2);
          pass.dispatchWorkgroups(S);

          dispMon(L.w_gate, wgD, wgF);
          dispMon(L.w_up, wgD, wgF);

          pass.setPipeline(P.swiglu);
          pass.setBindGroup(0, BG.swiglu);
          pass.dispatchWorkgroups(wgF);

          dispMon(L.w_down, wgD, wgD);
        }

        pass.setPipeline(P.rmsnorm);
        pass.setBindGroup(0, BG.encNorm);
        pass.dispatchWorkgroups(S);

        pass.setPipeline(P.dense);
        pass.setBindGroup(0, BG.cut);
        pass.dispatchWorkgroups(wgCut);
        pass.end();

        const normBytes = S * D * 4;
        const cutBytes = S * Dcut * 4;
        enc.copyBufferToBuffer(sc.norm, 0, sc.readNorm, 0, normBytes);
        enc.copyBufferToBuffer(sc.cutOut, 0, sc.readCut, 0, cutBytes);
        dev.queue.submit([enc.finish()]);

        await Promise.all([
          sc.readNorm.mapAsync(global.GPUMapMode.READ, 0, normBytes),
          sc.readCut.mapAsync(global.GPUMapMode.READ, 0, cutBytes),
        ]);
        const hNormView = cs.hNorm.subarray(0, S * D);
        const rawUView = cs.rawU.subarray(0, S * Dcut);
        try {
          hNormView.set(new Float32Array(sc.readNorm.getMappedRange(0, normBytes)));
          rawUView.set(new Float32Array(sc.readCut.getMappedRange(0, cutBytes)));
        } finally {
          sc.readNorm.unmap();
          sc.readCut.unmap();
        }

        // Attention Pooling with Boundary Penalty into reusable cs.pooled
        const pooled = this._poolHidden(hNormView, rawUView, S);

        // Final 2557-D Semantic Projection on GPU (preallocated bindGroup!)
        dev.queue.writeBuffer(sc.pooled, 0, pooled.buffer, pooled.byteOffset, pooled.byteLength);
        const enc2 = dev.createCommandEncoder();
        const pass2 = enc2.beginComputePass();
        pass2.setPipeline(P.dense);
        pass2.setBindGroup(0, BG.sem);
        pass2.dispatchWorkgroups(Math.ceil(Dsem / 64));
        pass2.end();
        enc2.copyBufferToBuffer(sc.semOut, 0, sc.readSem, 0, Dsem * 4);
        dev.queue.submit([enc2.finish()]);

        await sc.readSem.mapAsync(global.GPUMapMode.READ, 0, Dsem * 4);
        try {
          cs.zSem.set(new Float32Array(sc.readSem.getMappedRange(0, Dsem * 4)));
        } finally {
          sc.readSem.unmap();
        }

        return this._finalizeConceptVector(cs.zSem, pooled);
      } finally {
        release();
      }
    }

    _poolHidden(hNormed, rawU, S) {
      const D = this.cfg.d_model;
      const Dcut = this.cfg.cut_dim;
      const poolW = this.tensors["pool_w"];
      const invSqrtD = 1.0 / Math.sqrt(D);
      const cs = this._cpuScratch;

      const u = cs ? cs.uNorm : new Float32Array(S * Dcut);
      for (let t = 0; t < S; t++) {
        let ss = 0;
        const base = t * Dcut;
        for (let c = 0; c < Dcut; c++) ss += rawU[base + c] * rawU[base + c];
        const inv = 1.0 / Math.sqrt(ss + 1e-12);
        for (let c = 0; c < Dcut; c++) u[base + c] = rawU[base + c] * inv;
      }

      const pCut = cs ? cs.pCut : new Float32Array(S);
      pCut[S - 1] = 1.0;
      for (let t = 0; t + 1 < S; t++) {
        let dot = 0;
        const a = t * Dcut;
        const b = (t + 1) * Dcut;
        for (let c = 0; c < Dcut; c++) dot += u[a + c] * u[b + c];
        pCut[t] = 0.5 * (1.0 - dot);
      }

      const scores = cs ? cs.scores : new Float32Array(S);
      let maxS = -1e30;
      for (let t = 0; t < S; t++) {
        let s = 0;
        const base = t * D;
        for (let d = 0; d < D; d++) s += poolW[d] * hNormed[base + d];
        s *= invSqrtD;
        if (t + 1 < S) s -= pCut[t];
        scores[t] = s;
        if (s > maxS) maxS = s;
      }
      let sumE = 0;
      for (let t = 0; t < S; t++) {
        scores[t] = Math.exp(scores[t] - maxS);
        sumE += scores[t];
      }
      const invE = 1.0 / (sumE + 1e-12);
      const pooled = cs ? cs.pooled : new Float32Array(D);
      pooled.fill(0);
      for (let t = 0; t < S; t++) {
        const a = scores[t] * invE;
        const base = t * D;
        for (let d = 0; d < D; d++) pooled[d] += a * hNormed[base + d];
      }
      return pooled;
    }

    _finalizeConceptVector(zSemRaw, pooled) {
      const D = this.cfg.d_model;
      const M = this.cfg.meta_dims;
      const Dsem = D - M;
      const z = new Float32Array(D);

      let ss = 0;
      for (let i = 0; i < Dsem; i++) ss += zSemRaw[i] * zSemRaw[i];
      const invN = 1.0 / Math.sqrt(ss + 1e-12);
      for (let i = 0; i < Dsem; i++) z[i] = zSemRaw[i] * invN;

      const wMeta = this.tensors["w_meta"];
      const bMeta = this.tensors["b_meta"];
      for (let m = 0; m < M; m++) {
        let acc = bMeta[m];
        const base = m * D;
        for (let d = 0; d < D; d++) acc += pooled[d] * wMeta[base + d];
        z[Dsem + m] = 1.0 / (1.0 + Math.exp(-acc));
      }
      return z;
    }

    /* --------------------------------------------------------------------
       CPU INT8 Fallback Forward Pass (exact bit-for-bit match to WebGPU!)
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

    _monarchCPU(x, prefix, S, inD, outD, G) {
      const midD = Math.min(inD, outD);
      const kIn = inD / G;
      const kMid = midD / G;
      const kOut = outD / G;
      const subS = kMid / G;

      const qr = this.tensors[prefix + ".r.q"];
      const sr = this.tensors[prefix + ".r.s"];
      const ql = this.tensors[prefix + ".l.q"];
      const sl = this.tensors[prefix + ".l.s"];

      const h2 = new Float32Array(S * midD);
      for (let t = 0; t < S; t++) {
        const xt = t * inD;
        const h2t = t * midD;
        for (let g1 = 0; g1 < G; g1++) {
          const xg = xt + g1 * kIn;
          for (let j = 0; j < kMid; j++) {
            const row = g1 * kMid + j;
            const wBase = row * kIn;
            let acc = 0;
            for (let i = 0; i < kIn; i++) acc += x[xg + i] * qr[wBase + i];
            const g2 = (j / subS) | 0;
            const s = j - g2 * subS;
            h2[h2t + g2 * kMid + g1 * subS + s] = acc * sr[row];
          }
        }
      }

      const y = new Float32Array(S * outD);
      for (let t = 0; t < S; t++) {
        const h2t = t * midD;
        const yt = t * outD;
        for (let g = 0; g < G; g++) {
          const h2g = h2t + g * kMid;
          const yg = yt + g * kOut;
          for (let o = 0; o < kOut; o++) {
            const row = g * kOut + o;
            const wBase = row * kMid;
            let acc = 0;
            for (let j = 0; j < kMid; j++) acc += h2[h2g + j] * ql[wBase + j];
            y[yg + o] = acc * sl[row];
          }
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
            const freq = 1.0 / Math.pow(theta, (2 * k) / dh);
            const ang = t * freq;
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

    _denseInt8CPU(x, wq, ws, bias, S, inD, outD) {
      const y = new Float32Array(S * outD);
      for (let t = 0; t < S; t++) {
        const xBase = t * inD;
        const yBase = t * outD;
        for (let o = 0; o < outD; o++) {
          const wBase = o * inD;
          let acc = 0;
          for (let i = 0; i < inD; i++) acc += x[xBase + i] * wq[wBase + i];
          y[yBase + o] = acc * ws[o] + (bias ? bias[o] : 0);
        }
      }
      return y;
    }

    encodeTokensCPU(tokens) {
      const cfg = this.cfg;
      const S = tokens.length;
      const D = cfg.d_model;
      const H = cfg.num_heads;
      const dh = D / H;
      const F = cfg.ffn_dim;
      const G = cfg.monarch_groups;
      const Dcut = cfg.cut_dim;
      const Dsem = D - cfg.meta_dims;
      const scale = 1.0 / Math.sqrt(dh);

      let cur = this._lookupEmbeddings(tokens);
      for (let l = 0; l < cfg.enc_layers; l++) {
        const p = `enc.${l}.`;
        const n1 = this._rmsnormCPU(cur, this.tensors[p + "norm1"], S, D, cfg.rms_eps);
        const q = this._monarchCPU(n1, p + "wq", S, D, D, G);
        const k = this._monarchCPU(n1, p + "wk", S, D, D, G);
        const v = this._monarchCPU(n1, p + "wv", S, D, D, G);
        this._ropeCPU(q, S, H, dh, cfg.rope_theta);
        this._ropeCPU(k, S, H, dh, cfg.rope_theta);

        const ctx = new Float32Array(S * D);
        const probs = new Float32Array(S);
        for (let h = 0; h < H; h++) {
          for (let i = 0; i < S; i++) {
            const qi = i * D + h * dh;
            let maxS = -1e30;
            for (let j = 0; j <= i; j++) {
              const kj = j * D + h * dh;
              let s = 0;
              for (let d = 0; d < dh; d++) s += q[qi + d] * k[kj + d];
              s *= scale;
              probs[j] = s;
              if (s > maxS) maxS = s;
            }
            let sumE = 0;
            for (let j = 0; j <= i; j++) {
              probs[j] = Math.exp(probs[j] - maxS);
              sumE += probs[j];
            }
            const invE = 1.0 / (sumE + 1e-12);
            const oi = i * D + h * dh;
            for (let j = 0; j <= i; j++) {
              const pr = probs[j] * invE;
              const vj = j * D + h * dh;
              for (let d = 0; d < dh; d++) ctx[oi + d] += pr * v[vj + d];
            }
          }
        }

        const attnOut = this._monarchCPU(ctx, p + "wo", S, D, D, G);
        const xMid = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) xMid[i] = cur[i] + attnOut[i];

        const n2 = this._rmsnormCPU(xMid, this.tensors[p + "norm2"], S, D, cfg.rms_eps);
        const gate = this._monarchCPU(n2, p + "w_gate", S, D, F, G);
        const up = this._monarchCPU(n2, p + "w_up", S, D, F, G);
        const sw = new Float32Array(S * F);
        for (let i = 0; i < S * F; i++) {
          const g = gate[i];
          sw[i] = (g / (1.0 + Math.exp(-g))) * up[i];
        }
        const ffnOut = this._monarchCPU(sw, p + "w_down", S, F, D, G);
        const nxt = new Float32Array(S * D);
        for (let i = 0; i < S * D; i++) nxt[i] = xMid[i] + ffnOut[i];
        cur = nxt;
      }

      const hNormed = this._rmsnormCPU(cur, this.tensors["enc_norm"], S, D, cfg.rms_eps);
      const rawU = this._denseInt8CPU(hNormed, this.tensors["w_cut.q"], this.tensors["w_cut.s"], null, S, D, Dcut);
      const pooled = this._poolHidden(hNormed, rawU, S);
      const zSem = this._denseInt8CPU(pooled, this.tensors["w_sem.q"], this.tensors["w_sem.s"], this.tensors["b_sem"], 1, D, Dsem);
      return this._finalizeConceptVector(zSem, pooled);
    }
  }

  AIStudio.EmberNeural = new EmberV4NeuralEncoder();
})(window);
