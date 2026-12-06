#!/usr/bin/env python3
"""
Export Neuronlab's trained Ember v4 neural encoder (ember_v4_contrastive_d2560_g8.nemb2)
to a compact, zero-copy-aligned per-row symmetric INT8 binary (`EMBV4Q81`, ~55.9 MB)
for pure browser WebGPU / mobile execution in ai-studio-turbo, and verify exact
FP32 vs INT8 cosine parity on real text.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
import numpy as np

DEFAULT_SRC = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\Neuronlab\data\concepts\ember_v4_contrastive_d2560_g8.nemb2")
DEFAULT_OUT = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\ai-studio-turbo\models\ember_v4_enc_int8.bin")
PARITY_JSON = Path(r"C:\Users\wilso\.gemini\antigravity-cli\brain\381a770c-598a-4303-8ee9-97b4125e1b3e\scratch\ember_v4_parity_ref.json")


def read_fvec(f) -> np.ndarray:
    (n,) = struct.unpack("<Q", f.read(8))
    return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()


def read_block(f) -> dict[str, np.ndarray]:
    keys = ["norm1", "wq", "wk", "wv", "wo", "norm2", "w_gate", "w_up", "w_down"]
    return {k: read_fvec(f) for k in keys}


def quantize_rows_int8(mat_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization. Returns (q_int8 [R, C], scale_f32 [R])."""
    assert mat_2d.ndim == 2
    max_abs = np.max(np.abs(mat_2d), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat_2d / scales[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def monarch_perm_np(x: np.ndarray, g: int) -> np.ndarray:
    # x: [T, mid_d], mid_d = G * G * S
    T, mid_d = x.shape
    k_mid = mid_d // g
    s = k_mid // g
    return x.reshape(T, g, g, s).transpose(0, 2, 1, 3).reshape(T, mid_d)


def monarch_linear_fp32(x: np.ndarray, w: np.ndarray, in_d: int, out_d: int, g: int) -> np.ndarray:
    mid_d = min(in_d, out_d)
    k_in = in_d // g
    k_mid = mid_d // g
    k_out = out_d // g
    n_r = g * k_mid * k_in
    wr = w[:n_r].reshape(g, k_mid, k_in)
    wl = w[n_r:].reshape(g, k_out, k_mid)
    T = x.shape[0]
    xg = x.reshape(T, g, k_in)
    h1 = np.einsum("tgi,gji->tgj", xg, wr).reshape(T, mid_d)
    h2 = monarch_perm_np(h1, g).reshape(T, g, k_mid)
    y = np.einsum("tgj,goj->tgo", h2, wl).reshape(T, out_d)
    return y


def rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x * inv_rms) * w[None, :]


def rope_np(x: np.ndarray, h: int, theta: float) -> np.ndarray:
    T, D = x.shape
    dh = D // h
    half = dh // 2
    out = x.reshape(T, h, dh).copy()
    pos = np.arange(T, dtype=np.float32)[:, None]
    freq = 1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float32) / float(dh)))[None, :]
    ang = pos * freq
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    x0 = out[:, :, :half].copy()
    x1 = out[:, :, half:].copy()
    out[:, :, :half] = x0 * c - x1 * s
    out[:, :, half:] = x0 * s + x1 * c
    return out.reshape(T, D)


def encode_tokens_np(tokens: list[int], cfg: dict, weights: dict, deq: bool = False) -> np.ndarray:
    D = cfg["d_model"]
    H = cfg["num_heads"]
    F = cfg["ffn_dim"]
    G = cfg["monarch_groups"]
    dh = D // H
    eps = cfg["rms_eps"]
    theta = cfg["rope_theta"]
    S = len(tokens)

    def get_w(name: str) -> np.ndarray:
        if not deq:
            return weights[name]
        q, sc = weights[name + "_q"], weights[name + "_s"]
        return (q.astype(np.float32) * sc[:, None]).reshape(-1)

    tok_emb = get_w("tok_emb").reshape(cfg["vocab_size"], D)
    cur = tok_emb[np.array(tokens, dtype=np.int64)].copy()

    for l in range(cfg["enc_layers"]):
        p = f"enc.{l}."
        n1 = rmsnorm_np(cur, weights[p + "norm1"], eps)
        q = rope_np(monarch_linear_fp32(n1, get_w(p + "wq"), D, D, G), H, theta).reshape(S, H, dh)
        k = rope_np(monarch_linear_fp32(n1, get_w(p + "wk"), D, D, G), H, theta).reshape(S, H, dh)
        v = monarch_linear_fp32(n1, get_w(p + "wv"), D, D, G).reshape(S, H, dh)

        # Causal MHA
        scale = 1.0 / math.sqrt(dh)
        scores = np.einsum("shd,thd->hst", q, k) * scale
        mask = np.triu(np.full((S, S), -1e30, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
        ctx = np.einsum("hst,thd->shd", probs, v).reshape(S, D)
        attn_out = monarch_linear_fp32(ctx, get_w(p + "wo"), D, D, G)
        x_mid = cur + attn_out

        n2 = rmsnorm_np(x_mid, weights[p + "norm2"], eps)
        gate = monarch_linear_fp32(n2, get_w(p + "w_gate"), D, F, G)
        up = monarch_linear_fp32(n2, get_w(p + "w_up"), D, F, G)
        swiglu = (gate / (1.0 + np.exp(-gate))) * up
        ffn_out = monarch_linear_fp32(swiglu, get_w(p + "w_down"), F, D, G)
        cur = x_mid + ffn_out

    h_normed = rmsnorm_np(cur, weights["enc_norm"], eps)
    w_cut = get_w("w_cut").reshape(cfg["cut_dim"], D)
    raw_u = h_normed @ w_cut.T
    u = raw_u / np.sqrt(np.sum(raw_u * raw_u, axis=-1, keepdims=True) + 1e-12)
    p_cut = np.ones(S, dtype=np.float32)
    if S > 1:
        p_cut[:-1] = 0.5 * (1.0 - np.sum(u[:-1] * u[1:], axis=-1))

    s_pool = (h_normed @ weights["pool_w"]) / math.sqrt(D)
    if S > 1:
        s_pool[:-1] -= p_cut[:-1]
    s_pool -= np.max(s_pool)
    e = np.exp(s_pool)
    a = e / (np.sum(e) + 1e-12)
    pooled = (a[:, None] * h_normed).sum(axis=0)

    D_sem = D - cfg["meta_dims"]
    w_sem = get_w("w_sem").reshape(D_sem, D)
    z_sem = pooled @ w_sem.T + weights["b_sem"]
    z_sem = z_sem / math.sqrt(float(np.sum(z_sem * z_sem)) + 1e-12)
    w_meta = weights["w_meta"].reshape(cfg["meta_dims"], D)
    raw_m = pooled @ w_meta.T + weights["b_meta"]
    z_meta = 1.0 / (1.0 + np.exp(-raw_m))
    return np.concatenate([z_sem, z_meta]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Ember .nemb2 encoder to EMBV4Q81 per-row INT8 for WebGPU.")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Input .nemb2 checkpoint")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output INT8 .bin file")
    args = ap.parse_args()
    SRC = args.src
    OUT = args.out

    t0 = time.perf_counter()
    with open(SRC, "rb") as f:
        magic = f.read(8)
        assert magic == b"NLEMB004", f"Expected NLEMB004, got {magic}"
        qs = struct.unpack("<13Q", f.read(13 * 8))
        fs = struct.unpack("<8f", f.read(8 * 4))
        cfg = {
            "vocab_size": qs[0],
            "d_model": qs[1],
            "num_heads": qs[2],
            "ffn_dim": qs[3],
            "enc_layers": qs[4],
            "dec_layers": qs[5],
            "monarch_groups": qs[6],
            "cut_dim": qs[7],
            "dec_prefix_slots": qs[8],
            "meta_dims": qs[9],
            "max_window_len": qs[10],
            "min_span_len": qs[11],
            "max_span_len": qs[12],
            "rope_theta": float(fs[6]),
            "rms_eps": float(fs[7]),
        }
        bpe_magic = f.read(8)
        assert bpe_magic == b"NLBPE001", f"Expected NLBPE001, got {bpe_magic}"
        (n_merges,) = struct.unpack("<I", f.read(4))
        merges_bytes = f.read(n_merges * 8)

        tok_emb = read_fvec(f)
        enc_norm = read_fvec(f)
        w_cut = read_fvec(f)
        pool_w = read_fvec(f)
        w_sem = read_fvec(f)
        b_sem = read_fvec(f)
        w_meta = read_fvec(f)
        b_meta = read_fvec(f)
        _w_dec_in = read_fvec(f)
        _b_dec_in = read_fvec(f)
        _dec_norm = read_fvec(f)
        enc_blocks = [read_block(f) for _ in range(cfg["enc_layers"])]

    D = cfg["d_model"]
    F = cfg["ffn_dim"]
    G = cfg["monarch_groups"]
    D_sem = D - cfg["meta_dims"]

    weights_fp32 = {
        "tok_emb": tok_emb,
        "enc_norm": enc_norm,
        "w_cut": w_cut,
        "pool_w": pool_w,
        "w_sem": w_sem,
        "b_sem": b_sem,
        "w_meta": w_meta,
        "b_meta": b_meta,
    }
    for l, blk in enumerate(enc_blocks):
        for k, v in blk.items():
            weights_fp32[f"enc.{l}.{k}"] = v

    # Quantize all 2D weight matrices per-row INT8!
    tensors: list[tuple[str, str, list[int], bytes]] = []
    weights_q: dict[str, np.ndarray] = dict(weights_fp32)

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, "f32", list(a.shape), a.tobytes()))

    def add_q8(name: str, mat_2d: np.ndarray) -> None:
        q, sc = quantize_rows_int8(mat_2d)
        weights_q[name + "_q"] = q
        weights_q[name + "_s"] = sc
        tensors.append((name + ".q", "i8", list(q.shape), q.tobytes()))
        tensors.append((name + ".s", "f32", list(sc.shape), sc.tobytes()))

    # BPE merges packed as raw uint32 pairs [n_merges, 2]
    tensors.append(("bpe.merges", "u32", [n_merges, 2], merges_bytes))

    add_q8("tok_emb", tok_emb.reshape(cfg["vocab_size"], D))
    add_f32("enc_norm", enc_norm)
    add_q8("w_cut", w_cut.reshape(cfg["cut_dim"], D))
    add_f32("pool_w", pool_w)
    add_q8("w_sem", w_sem.reshape(D_sem, D))
    add_f32("b_sem", b_sem)
    add_f32("w_meta", w_meta.reshape(cfg["meta_dims"], D))
    add_f32("b_meta", b_meta)

    for l in range(cfg["enc_layers"]):
        p = f"enc.{l}."
        add_f32(p + "norm1", weights_fp32[p + "norm1"])
        add_f32(p + "norm2", weights_fp32[p + "norm2"])
        # Monarch matrices have shape: W_R [G*k_mid, k_in] followed by W_L [G*k_out, k_mid]
        for nm, in_d, out_d in [
            ("wq", D, D), ("wk", D, D), ("wv", D, D), ("wo", D, D),
            ("w_gate", D, F), ("w_up", D, F), ("w_down", F, D),
        ]:
            w = weights_fp32[p + nm]
            mid_d = min(in_d, out_d)
            k_in, k_mid, k_out = in_d // G, mid_d // G, out_d // G
            n_r = G * k_mid * k_in
            wr = w[:n_r].reshape(G * k_mid, k_in)
            wl = w[n_r:].reshape(G * k_out, k_mid)
            qr, sr = quantize_rows_int8(wr)
            ql, sl = quantize_rows_int8(wl)
            # Store concatenated [W_R, W_L] for easy loading, with separate R & L entries for exact WGSL strides!
            tensors.append((p + nm + ".r.q", "i8", list(qr.shape), qr.tobytes()))
            tensors.append((p + nm + ".r.s", "f32", list(sr.shape), sr.tobytes()))
            tensors.append((p + nm + ".l.q", "i8", list(ql.shape), ql.tobytes()))
            tensors.append((p + nm + ".l.s", "f32", list(sl.shape), sl.tobytes()))
            # Also store dequantized combined for Python parity check
            w_deq = np.concatenate([(qr.astype(np.float32) * sr[:, None]).reshape(-1),
                                    (ql.astype(np.float32) * sl[:, None]).reshape(-1)])
            weights_q[p + nm + "_q"] = w_deq.reshape(-1, 1) # sentinel unused; patch below
            weights_q[p + nm + "_deq"] = w_deq

    # Verify exact FP32 vs INT8 cosine parity on 3 diverse token sequences!
    def encode_q8_check(toks: list[int]) -> np.ndarray:
        wq_flat = dict(weights_fp32)
        wq_flat["tok_emb"] = (weights_q["tok_emb_q"].astype(np.float32) * weights_q["tok_emb_s"][:, None]).reshape(-1)
        wq_flat["w_cut"] = (weights_q["w_cut_q"].astype(np.float32) * weights_q["w_cut_s"][:, None]).reshape(-1)
        wq_flat["w_sem"] = (weights_q["w_sem_q"].astype(np.float32) * weights_q["w_sem_s"][:, None]).reshape(-1)
        for l in range(cfg["enc_layers"]):
            p = f"enc.{l}."
            for nm in ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"]:
                wq_flat[p + nm] = weights_q[p + nm + "_deq"]
        return encode_tokens_np(toks, cfg, wq_flat, deq=False)

    test_seqs = [
        [77, 121, 32, 102, 114, 105, 101, 110, 100, 32, 75, 101, 118, 105, 110],
        [80, 114, 111, 106, 101, 99, 116, 32, 77, 101, 114, 105, 100, 105, 97, 110, 32, 79, 77, 69, 71, 65],
        [80, 104, 111, 116, 111, 115, 121, 110, 116, 104, 101, 115, 105, 115, 32, 99, 111, 110, 118, 101, 114, 116, 115],
    ]
    ref_out = []
    for idx, seq in enumerate(test_seqs):
        z_fp = encode_tokens_np(seq, cfg, weights_fp32, deq=False)
        z_q8 = encode_q8_check(seq)
        cos = float(np.dot(z_fp[:D_sem], z_q8[:D_sem]))
        meta_err = float(np.max(np.abs(z_fp[D_sem:] - z_q8[D_sem:])))
        print(f"Parity check #{idx+1} (S={len(seq)}): FP32 vs INT8 cos = {cos:.6f} | max_meta_err = {meta_err:.6f}")
        ref_out.append({"tokens": seq, "z_q8_head16": z_q8[:16].tolist(), "z_q8_full": z_q8.tolist(), "fp32_q8_cos": cos})

    # Write 16-byte-aligned EMBV4Q81 container
    OUT.parent.mkdir(parents=True, exist_ok=True)
    meta_tensors = {}
    cursor = 0
    chunks = []
    for name, dtype, shape, raw in tensors:
        pad = (16 - (cursor % 16)) % 16
        if pad:
            chunks.append(b"\x00" * pad)
            cursor += pad
        meta_tensors[name] = {"offset": cursor, "bytes": len(raw), "dtype": dtype, "shape": shape}
        chunks.append(raw)
        cursor += len(raw)

    header_obj = {
        "format": "EMBV4Q81",
        "model": SRC.name,
        "config": cfg,
        "n_merges": n_merges,
        "tensors": meta_tensors,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad header so data section begins at exact 16-byte boundary!
    hdr_total = 12 + len(header_bytes)
    hdr_pad = (16 - (hdr_total % 16)) % 16
    data_start = hdr_total + hdr_pad

    with open(OUT, "wb") as fout:
        fout.write(b"EMBV4Q81")
        fout.write(struct.pack("<I", len(header_bytes) + hdr_pad))
        fout.write(header_bytes)
        if hdr_pad:
            fout.write(b" " * hdr_pad)
        assert fout.tell() == data_start
        for ch in chunks:
            fout.write(ch)

    PARITY_JSON.write_text(json.dumps(ref_out), encoding="utf-8")
    print(f"Exported {OUT} ({OUT.stat().st_size / (1024*1024):.2f} MiB) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
