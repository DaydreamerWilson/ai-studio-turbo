#!/usr/bin/env python3
"""
Export Neuronlab's trained Ember v7 Split-Subspace encoder (ember_v7_split_d1024_6e4d.nemb2, NLEMB006)
and Spark v4 6L 3B-trained Z-Space Retriever (spark_v4_v7_6l_d1024_r1024.nspark, NLSPK003)
to compact, 16-byte-aligned per-row symmetric INT8 binaries for browser WebGPU / CPU
execution in ai-studio-turbo:
  - models/ember_v7_enc_int8.bin  (EMBV7Q81, ~69.5 MiB)
  - models/spark_v4_int8.bin      (SPKV4Q81, ~62.5 MiB)
Also verifies exact FP32 vs INT8 cosine parity (>0.999) end-to-end (Ember v7 -> Spark v4)
including Split-Subspace 1/sqrt(2) normalization and residual_dims=512 skip,
and writes parity reference vectors for Node.js verification.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
import numpy as np

DEFAULT_EMBER_SRC = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\Neuronlab\data\concepts\ember_v7_split_d1024_6e4d.nemb2")
DEFAULT_SPARK_SRC = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\Neuronlab\data\concepts\spark_v41_v7_kw_6l_d1024_r1024.nspark")
DEFAULT_EMBER_OUT = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\ai-studio-turbo\models\ember_v7_enc_int8.bin")
DEFAULT_SPARK_OUT = Path(r"C:\Users\wilso\OneDrive\Documents\Sandbox\ai-studio-turbo\models\spark_v4_int8.bin")
PARITY_REF_OUT    = Path(r"C:\Users\wilso\.gemini\antigravity-cli\brain\381a770c-598a-4303-8ee9-97b4125e1b3e\scratch\ember_v7_spark_v4_web_parity_ref.json")


def read_fvec(f) -> np.ndarray:
    (n,) = struct.unpack("<Q", f.read(8))
    return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()


def read_block(f) -> dict[str, np.ndarray]:
    keys = ["norm1", "wq", "wk", "wv", "wo", "norm2", "w_gate", "w_up", "w_down"]
    return {k: read_fvec(f) for k in keys}


def quantize_rows_int8(mat_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert mat_2d.ndim == 2
    max_abs = np.max(np.abs(mat_2d), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat_2d / scales[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def write_packed_bin(out_path: Path, magic: bytes, cfg: dict, tensors: list[tuple[str, str, list[int], bytes]]) -> int:
    assert len(magic) == 8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_tensors = {}
    offset = 0
    for name, dtype, shape, raw in tensors:
        pad = (16 - (offset % 16)) % 16
        offset += pad
        header_tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "offset": offset,
            "bytes": len(raw),
        }
        offset += len(raw)

    hdr_obj = {"config": cfg, "tensors": header_tensors}
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    # Pad header so dataStart = 12 + hdr_len is 16-byte aligned!
    rem = (12 + len(hdr_bytes)) % 16
    if rem != 0:
        hdr_bytes += b" " * (16 - rem)

    with open(out_path, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        cur = 0
        for name, dtype, shape, raw in tensors:
            target = header_tensors[name]["offset"]
            if target > cur:
                f.write(b"\x00" * (target - cur))
                cur = target
            f.write(raw)
            cur += len(raw)
    return out_path.stat().st_size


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


def normalize_ember_sem_np(z_s: np.ndarray, sem_ret_dims: int) -> np.ndarray:
    """Exact match to Neuronlab normalize_ember2_sem_cpu (NLEMB006 Split-Subspace!)."""
    D_sem = z_s.shape[0]
    out = z_s.astype(np.float32).copy()
    if 0 < sem_ret_dims < D_sem:
        c_half = 0.7071067811865475  # 1 / sqrt(2)
        ss0 = float(np.sum(out[:sem_ret_dims] * out[:sem_ret_dims]))
        out[:sem_ret_dims] *= c_half / math.sqrt(ss0 + 1e-12)
        ss1 = float(np.sum(out[sem_ret_dims:] * out[sem_ret_dims:]))
        out[sem_ret_dims:] *= c_half / math.sqrt(ss1 + 1e-12)
    else:
        ss = float(np.sum(out * out))
        out *= 1.0 / math.sqrt(ss + 1e-12)
    return out


def ember_encode_and_segment_np(tokens: list[int], cfg: dict, w: dict, deq: bool = False) -> tuple[np.ndarray, list[np.ndarray]]:
    D = cfg["d_model"]
    H = cfg["num_heads"]
    F = cfg["ffn_dim"]
    dh = D // H
    eps = cfg["rms_eps"]
    theta = cfg["rope_theta"]
    M = cfg["meta_dims"]
    D_sem = D - M
    sem_ret_dims = int(cfg.get("sem_ret_dims", 0))
    S = len(tokens)

    def get_w(name: str, shape: tuple[int, int]) -> np.ndarray:
        if not deq:
            return w[name].reshape(shape)
        return (w[name + "_q"].astype(np.float32) * w[name + "_s"][:, None]).reshape(shape)

    tok_emb = get_w("tok_emb", (cfg["vocab_size"], D))
    cur = tok_emb[np.array(tokens, dtype=np.int64)].copy()

    for l in range(cfg["enc_layers"]):
        p = f"enc.{l}."
        n1 = rmsnorm_np(cur, w[p + "norm1"], eps)
        q = rope_np(n1 @ get_w(p + "wq", (D, D)).T, H, theta).reshape(S, H, dh)
        k = rope_np(n1 @ get_w(p + "wk", (D, D)).T, H, theta).reshape(S, H, dh)
        v = (n1 @ get_w(p + "wv", (D, D)).T).reshape(S, H, dh)

        scores = np.einsum("shd,thd->hst", q, k) * (1.0 / math.sqrt(dh))
        scores = scores + np.triu(np.full((S, S), -1e30, dtype=np.float32), k=1)[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
        ctx = np.einsum("hst,thd->shd", probs, v).reshape(S, D)
        x_mid = cur + (ctx @ get_w(p + "wo", (D, D)).T)

        n2 = rmsnorm_np(x_mid, w[p + "norm2"], eps)
        gate = n2 @ get_w(p + "w_gate", (F, D)).T
        up = n2 @ get_w(p + "w_up", (F, D)).T
        sw = (gate / (1.0 + np.exp(-gate))) * up
        cur = x_mid + (sw @ get_w(p + "w_down", (D, F)).T)

    h_normed = rmsnorm_np(cur, w["enc_norm"], eps)
    raw_u = h_normed @ get_w("w_cut", (cfg["cut_dim"], D)).T
    u = raw_u / np.sqrt(np.sum(raw_u * raw_u, axis=-1, keepdims=True) + 1e-12)
    p_cut = np.ones(S, dtype=np.float32)
    if S > 1:
        p_cut[:-1] = 0.5 * (1.0 - np.sum(u[:-1] * u[1:], axis=-1))

    w_sem = get_w("w_sem", (D_sem, D))
    b_sem = w["b_sem"]
    w_meta = w["w_meta"].reshape(M, D)
    b_meta = w["b_meta"]
    pool_w = w["pool_w"]
    inv_sqrt_d = 1.0 / math.sqrt(D)

    def pool_span(s0: int, e0: int, is_whole: bool) -> np.ndarray:
        slen = e0 - s0 + 1
        h_sub = h_normed[s0 : e0 + 1]
        sc = (h_sub @ pool_w) * inv_sqrt_d
        for j in range(slen):
            pos = s0 + j
            if pos + 1 < S:
                if is_whole:
                    sc[j] -= p_cut[pos]
                else:
                    sc[j] += p_cut[pos] if pos == e0 else -p_cut[pos]
        sc -= np.max(sc)
        ex = np.exp(sc)
        a = ex / (np.sum(ex) + 1e-12)
        pooled = (a[:, None] * h_sub).sum(axis=0)
        z_s = normalize_ember_sem_np(pooled @ w_sem.T + b_sem, sem_ret_dims)
        raw_m = pooled @ w_meta.T + b_meta
        z_m = 1.0 / (1.0 + np.exp(-raw_m))
        return np.concatenate([z_s, z_m]).astype(np.float32)

    z_full = pool_span(0, S - 1, is_whole=True)
    clauses = []
    cur_s = 0
    for t in range(S):
        slen = t - cur_s + 1
        is_last = (t + 1 == S)
        do_cut = is_last or (slen >= cfg["max_span_len"]) or (slen >= cfg["min_span_len"] and p_cut[t] >= 0.5)
        if do_cut:
            clauses.append(pool_span(cur_s, t, is_whole=False))
            cur_s = t + 1
    return z_full, clauses


def spark_encode_np(z_list: list[np.ndarray], ctx_len: int, cfg: dict, w: dict, deq: bool = False) -> np.ndarray:
    Z = cfg["z_in_dim"]
    M = cfg["meta_dims"]
    Z_sem = Z - M
    D = cfg["d_model"]
    H = cfg["num_heads"]
    F = cfg["ffn_dim"]
    R = cfg["ret_dim"]
    dh = D // H
    eps = cfg["rms_eps"]
    theta = cfg["rope_theta"]
    L = min(len(z_list), cfg["max_clauses"])
    C = min(ctx_len, max(0, L - 1))

    def get_w(name: str, shape: tuple[int, int]) -> np.ndarray:
        if not deq:
            return w[name].reshape(shape)
        return (w[name + "_q"].astype(np.float32) * w[name + "_s"][:, None]).reshape(shape)

    y_in = np.zeros((L, Z), dtype=np.float32)
    sem_scale = math.sqrt(float(Z_sem))
    for t in range(L):
        zt = z_list[t]
        y_in[t, :Z_sem] = zt[:Z_sem] * sem_scale
        y_in[t, Z_sem:Z] = (zt[Z_sem:Z] - 0.5) * 2.0

    cur = y_in @ get_w("w_in", (D, Z)).T + w["b_in"][None, :]
    if C > 0:
        cur[:C] += w["ctx_emb"][None, :]

    for l in range(cfg["num_layers"]):
        p = f"blk.{l}."
        n1 = rmsnorm_np(cur, w[p + "norm1"], eps)
        q = rope_np(n1 @ get_w(p + "wq", (D, D)).T, H, theta).reshape(L, H, dh)
        k = rope_np(n1 @ get_w(p + "wk", (D, D)).T, H, theta).reshape(L, H, dh)
        v = (n1 @ get_w(p + "wv", (D, D)).T).reshape(L, H, dh)

        # Bidirectional MHA (causal = 0!)
        scores = np.einsum("shd,thd->hst", q, k) * (1.0 / math.sqrt(dh))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True) + 1e-12
        ctx = np.einsum("hst,thd->shd", probs, v).reshape(L, D)
        x_mid = cur + (ctx @ get_w(p + "wo", (D, D)).T)

        n2 = rmsnorm_np(x_mid, w[p + "norm2"], eps)
        gate = n2 @ get_w(p + "w_gate", (F, D)).T
        up = n2 @ get_w(p + "w_up", (F, D)).T
        sw = (gate / (1.0 + np.exp(-gate))) * up
        cur = x_mid + (sw @ get_w(p + "w_down", (D, F)).T)

    h_normed = rmsnorm_np(cur, w["final_norm"], eps)
    h_sub = h_normed[C:L]
    sc = (h_sub @ w["pool_w"]) / math.sqrt(D)
    sc -= np.max(sc)
    ex = np.exp(sc)
    a = ex / (np.sum(ex) + 1e-12)
    pooled = (a[:, None] * h_sub).sum(axis=0)
    out = pooled @ get_w("w_out", (R, D)).T + w["b_out"]

    if cfg.get("residual_skip", False):
        res_dims = int(cfg.get("residual_dims", 0))
        copy_d = min(R, Z_sem, res_dims) if res_dims > 0 else min(R, Z_sem)
        z_anchor = z_list[C][:copy_d]
        zss = float(np.sum(z_anchor * z_anchor))
        if zss > 1e-12:
            out[:copy_d] += z_anchor / math.sqrt(zss)

    out = out / math.sqrt(float(np.sum(out * out)) + 1e-12)
    return out.astype(np.float32)


def export_ember(src: Path, out: Path) -> tuple[dict, dict, dict]:
    with open(src, "rb") as f:
        magic = f.read(8)
        assert magic in (b"NLEMB004", b"NLEMB005", b"NLEMB006"), f"Unexpected Ember magic: {magic}"
        qs = struct.unpack("<13Q", f.read(13 * 8))
        fs = struct.unpack("<8f", f.read(8 * 4))
        sem_ret_dims = 0
        if magic == b"NLEMB006":
            (sem_ret_dims,) = struct.unpack("<Q", f.read(8))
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
            "sem_ret_dims": int(sem_ret_dims),
        }
        assert cfg["monarch_groups"] == 1, f"Expected Dense G=1 Ember v7, got G={cfg['monarch_groups']}"
        assert cfg["sem_ret_dims"] == 512, f"Expected Ember v7 sem_ret_dims=512, got {cfg['sem_ret_dims']}"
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

    D, F, M = cfg["d_model"], cfg["ffn_dim"], cfg["meta_dims"]
    D_sem = D - M
    w_fp32 = {
        "tok_emb": tok_emb, "enc_norm": enc_norm, "w_cut": w_cut, "pool_w": pool_w,
        "w_sem": w_sem, "b_sem": b_sem, "w_meta": w_meta, "b_meta": b_meta,
    }
    for l, blk in enumerate(enc_blocks):
        for k, v in blk.items():
            w_fp32[f"enc.{l}.{k}"] = v

    w_q = dict(w_fp32)
    tensors: list[tuple[str, str, list[int], bytes]] = []
    tensors.append(("bpe.merges", "u32", [n_merges, 2], merges_bytes))

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, "f32", list(a.shape), a.tobytes()))

    def add_q8(name: str, mat_2d: np.ndarray) -> None:
        q, sc = quantize_rows_int8(mat_2d)
        w_q[name + "_q"] = q
        w_q[name + "_s"] = sc
        tensors.append((name + ".q", "i8", list(q.shape), q.tobytes()))
        tensors.append((name + ".s", "f32", list(sc.shape), sc.tobytes()))

    add_q8("tok_emb", tok_emb.reshape(cfg["vocab_size"], D))
    add_f32("enc_norm", enc_norm)
    add_q8("w_cut", w_cut.reshape(cfg["cut_dim"], D))
    add_f32("pool_w", pool_w)
    add_q8("w_sem", w_sem.reshape(D_sem, D))
    add_f32("b_sem", b_sem)
    add_f32("w_meta", w_meta.reshape(M, D))
    add_f32("b_meta", b_meta)

    for l in range(cfg["enc_layers"]):
        p = f"enc.{l}."
        add_f32(p + "norm1", w_fp32[p + "norm1"])
        add_q8(p + "wq", w_fp32[p + "wq"].reshape(D, D))
        add_q8(p + "wk", w_fp32[p + "wk"].reshape(D, D))
        add_q8(p + "wv", w_fp32[p + "wv"].reshape(D, D))
        add_q8(p + "wo", w_fp32[p + "wo"].reshape(D, D))
        add_f32(p + "norm2", w_fp32[p + "norm2"])
        add_q8(p + "w_gate", w_fp32[p + "w_gate"].reshape(F, D))
        add_q8(p + "w_up", w_fp32[p + "w_up"].reshape(F, D))
        add_q8(p + "w_down", w_fp32[p + "w_down"].reshape(D, F))

    sz = write_packed_bin(out, b"EMBV7Q81", cfg, tensors)
    print(f"[export] Ember v7 Split-Subspace INT8 -> {out} ({sz / (1024*1024):.2f} MiB, sem_ret_dims={cfg['sem_ret_dims']})")
    return cfg, w_fp32, w_q


def export_spark(src: Path, out: Path) -> tuple[dict, dict, dict]:
    with open(src, "rb") as f:
        magic = f.read(8)
        assert magic in (b"NLSPK002", b"NLSPK003"), f"Expected NLSPK002/003, got {magic}"
        # SparkConfig struct layout on x86_64 Windows MinGW:
        # NLSPK002: 9 x uint64 (72 B) + 2 x float (8 B) + bool (1 B) + 7 B pad = 88 B
        # NLSPK003: + 1 x uint64 residual_dims (8 B) = 96 B
        cfg_size = 96 if magic == b"NLSPK003" else 88
        raw_cfg = f.read(cfg_size)
        qs = struct.unpack("<9Q", raw_cfg[:72])
        fs = struct.unpack("<2f", raw_cfg[72:80])
        res_skip = bool(raw_cfg[80])
        res_dims = struct.unpack("<Q", raw_cfg[88:96])[0] if magic == b"NLSPK003" else 0
        cfg = {
            "z_in_dim": qs[0],
            "meta_dims": qs[1],
            "d_model": qs[2],
            "num_heads": qs[3],
            "ffn_dim": qs[4],
            "num_layers": qs[5],
            "ret_dim": qs[6],
            "monarch_groups": qs[7],
            "max_clauses": qs[8],
            "rope_theta": float(fs[0]),
            "rms_eps": float(fs[1]),
            "residual_skip": res_skip,
            "residual_dims": int(res_dims),
        }
        assert cfg["monarch_groups"] == 1, f"Expected Dense G=1 Spark v4, got G={cfg['monarch_groups']}"
        assert cfg["num_layers"] == 6 and cfg["residual_dims"] == 512, f"Unexpected Spark v4 config: {cfg}"
        w_in = read_fvec(f)
        b_in = read_fvec(f)
        ctx_emb = read_fvec(f)
        final_norm = read_fvec(f)
        pool_w = read_fvec(f)
        w_out = read_fvec(f)
        b_out = read_fvec(f)
        blocks = [read_block(f) for _ in range(cfg["num_layers"])]

    Z, D, F, R = cfg["z_in_dim"], cfg["d_model"], cfg["ffn_dim"], cfg["ret_dim"]
    w_fp32 = {
        "w_in": w_in, "b_in": b_in, "ctx_emb": ctx_emb,
        "final_norm": final_norm, "pool_w": pool_w, "w_out": w_out, "b_out": b_out,
    }
    for l, blk in enumerate(blocks):
        for k, v in blk.items():
            w_fp32[f"blk.{l}.{k}"] = v

    w_q = dict(w_fp32)
    tensors: list[tuple[str, str, list[int], bytes]] = []

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, "f32", list(a.shape), a.tobytes()))

    def add_q8(name: str, mat_2d: np.ndarray) -> None:
        q, sc = quantize_rows_int8(mat_2d)
        w_q[name + "_q"] = q
        w_q[name + "_s"] = sc
        tensors.append((name + ".q", "i8", list(q.shape), q.tobytes()))
        tensors.append((name + ".s", "f32", list(sc.shape), sc.tobytes()))

    add_q8("w_in", w_in.reshape(D, Z))
    add_f32("b_in", b_in)
    add_f32("ctx_emb", ctx_emb)
    add_f32("final_norm", final_norm)
    add_f32("pool_w", pool_w)
    add_q8("w_out", w_out.reshape(R, D))
    add_f32("b_out", b_out)

    for l in range(cfg["num_layers"]):
        p = f"blk.{l}."
        add_f32(p + "norm1", w_fp32[p + "norm1"])
        add_q8(p + "wq", w_fp32[p + "wq"].reshape(D, D))
        add_q8(p + "wk", w_fp32[p + "wk"].reshape(D, D))
        add_q8(p + "wv", w_fp32[p + "wv"].reshape(D, D))
        add_q8(p + "wo", w_fp32[p + "wo"].reshape(D, D))
        add_f32(p + "norm2", w_fp32[p + "norm2"])
        add_q8(p + "w_gate", w_fp32[p + "w_gate"].reshape(F, D))
        add_q8(p + "w_up", w_fp32[p + "w_up"].reshape(F, D))
        add_q8(p + "w_down", w_fp32[p + "w_down"].reshape(D, F))

    sz = write_packed_bin(out, b"SPKV4Q81", cfg, tensors)
    print(f"[export] Spark v4 (6L) INT8 -> {out} ({sz / (1024*1024):.2f} MiB, residual_dims={cfg['residual_dims']})")
    return cfg, w_fp32, w_q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ember-src", type=Path, default=DEFAULT_EMBER_SRC)
    ap.add_argument("--spark-src", type=Path, default=DEFAULT_SPARK_SRC)
    ap.add_argument("--ember-out", type=Path, default=DEFAULT_EMBER_OUT)
    ap.add_argument("--spark-out", type=Path, default=DEFAULT_SPARK_OUT)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ecfg, ew_fp, ew_q = export_ember(args.ember_src, args.ember_out)
    scfg, sw_fp, sw_q = export_spark(args.spark_src, args.spark_out)

    # End-to-end FP32 vs INT8 parity check on synthetic token sequences (standalone + with prior ctx!)
    test_cases = [
        {"name": "standalone_short", "toks": [258, 72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 46], "ctx_toks": []},
        {"name": "standalone_multi_clause", "toks": [300 + (i * 37) % 7500 for i in range(42)], "ctx_toks": []},
        {"name": "with_ctx_coref", "toks": [400 + (i * 53) % 7500 for i in range(28)], "ctx_toks": [500 + (i * 41) % 7500 for i in range(24)]},
    ]

    refs = []
    for tc in test_cases:
        # FP32 path
        zf_fp, cl_fp = ember_encode_and_segment_np(tc["toks"], ecfg, ew_fp, deq=False)
        seq_fp = []
        ctx_len_fp = 0
        if tc["ctx_toks"]:
            _, ccl_fp = ember_encode_and_segment_np(tc["ctx_toks"], ecfg, ew_fp, deq=False)
            ccl_fp = ccl_fp[-8:]
            seq_fp.extend(ccl_fp)
            ctx_len_fp = len(ccl_fp)
        seq_fp.append(zf_fp)
        seq_fp.extend(cl_fp[:15])
        r_fp = spark_encode_np(seq_fp, ctx_len_fp, scfg, sw_fp, deq=False)

        # INT8 path
        zf_q, cl_q = ember_encode_and_segment_np(tc["toks"], ecfg, ew_q, deq=True)
        seq_q = []
        ctx_len_q = 0
        if tc["ctx_toks"]:
            _, ccl_q = ember_encode_and_segment_np(tc["ctx_toks"], ecfg, ew_q, deq=True)
            ccl_q = ccl_q[-8:]
            seq_q.extend(ccl_q)
            ctx_len_q = len(ccl_q)
        seq_q.append(zf_q)
        seq_q.extend(cl_q[:15])
        r_q = spark_encode_np(seq_q, ctx_len_q, scfg, sw_q, deq=True)

        cos_e = float(np.dot(zf_fp[:-3], zf_q[:-3]))
        cos_s = float(np.dot(r_fp, r_q))
        print(f"[parity] {tc['name']:24s}: ember_z_full cos={cos_e:.6f} | spark_out cos={cos_s:.6f} (L_fp={len(seq_fp)}, L_q={len(seq_q)})")
        assert cos_e > 0.999, f"Ember INT8 parity failed: {cos_e}"
        assert cos_s > 0.999, f"Spark INT8 parity failed: {cos_s}"
        refs.append({
            "name": tc["name"],
            "toks": tc["toks"],
            "ctx_toks": tc["ctx_toks"],
            "r_fp32": [float(x) for x in r_fp],
            "r_int8": [float(x) for x in r_q],
        })

    PARITY_REF_OUT.parent.mkdir(parents=True, exist_ok=True)
    PARITY_REF_OUT.write_text(json.dumps(refs), encoding="utf-8")
    print(f"[done] Export & parity verified in {time.perf_counter() - t0:.1f}s -> {PARITY_REF_OUT}")


if __name__ == "__main__":
    main()
