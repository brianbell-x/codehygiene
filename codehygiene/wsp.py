"""codehygiene v0.8.0 — Minimal pure-Python + NumPy microwsp ABI v1.0 runtime and neural linker.

Executes compiled .wsp archives across 4 block primitives (byte_conv_prefix,
sparse_assoc, looped_state, banded_attn_readout) with exact float32 parity
against wsp.mjs, and links multiple .wsp packs with zero cross-module interference.

Forward execution (run_grid / run) uses only tensor math, 1D convolutions,
horizontal prefix sums, elementwise activations, 32-bit FNV-1a hashing with
sorted-key CSR table lookups, bounded recurrent/slot updates, and banded
relative-offset attention over raw (L, C) uint8 byte grids. Zero regexes,
zero AST parsing, zero string keyword matching, and zero eval exist in
forward execution.
"""

from __future__ import annotations

import copy
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ABI_VERSION = "microwsp-1.0"
DEFAULT_GRID_COLS = 128
DEFAULT_TAB_WIDTH = 2
MAX_LOOP_PASSES = 8
MAX_KEY_BUCKETS = 1 << 24
MAX_SIMHASH_DIM = 64

FNV_OFFSET = np.uint32(2166136261)  # 0x811C9DC5
FNV_PRIME = np.uint32(16777619)     # 0x01000193
HASH_COMBINE_SALT = np.uint32(0x9E3779B9)
SKIP_BIGRAM_SALT = np.uint32(0x517CC1B7)
SIMHASH_MIX_XOR = np.uint32(0x85EBCA6B)
SIMHASH_MIX_MUL = np.uint32(0xC2B2AE35)

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
_REQUIRED_ARCHIVE_KEYS = (
    "manifest",
    "trits",
    "vecs",
    "luts",
    "sp_keys",
    "sp_indptr",
    "sp_cols",
    "sp_vals",
)
_VALID_BLOCK_TYPES = frozenset({
    "byte_conv_prefix",
    "sparse_assoc",
    "looped_state",
    "banded_attn_readout",
})
_VALID_DIRECTIONS = frozenset({"forward", "backward"})
_VALID_SELECTS = frozenset({"first", "last", "unique_first"})
_VALID_REDUCES = frozenset({"sum", "max", "clamp01"})
_VALID_POOL_MODES = frozenset({"mean_max", "line_probs_mlp"})
_VALID_DOC_POOLS = frozenset({"max", "mean", "topk_mean"})
_VALID_SLOT_MODES = frozenset({"accumulate", "overwrite", "max"})
_VALID_READ_REDUCES = frozenset({"max", "sum", "concat"})
_VALID_BANK_POOLS = frozenset({"sum", "max"})
_F0 = np.float32(0.0)
_F05 = np.float32(0.5)
_F1 = np.float32(1.0)


# ---------------------------------------------------------------------------
# Deterministic uint32 Hash & Compile-Time Helpers
# ---------------------------------------------------------------------------

def fnv1a_bytes(data: bytes | bytearray | np.ndarray) -> int:
    """Deterministic 32-bit FNV-1a hash over raw byte values (bit-exact with JS)."""
    h = 2166136261
    for b in data:
        h = ((h ^ int(b)) * 16777619) & 0xFFFFFFFF
    return h


def hash_combine(a: int, b: int) -> int:
    """Deterministic uint32 order-sensitive hash combiner (bit-exact with JS)."""
    x = (((int(a) & 0xFFFFFFFF) ^ 0x9E3779B9) * 16777619) & 0xFFFFFFFF
    return ((x ^ (int(b) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF


def hash_skip_bigram_ids(a: int, b: int) -> int:
    """Deterministic uint32 combiner for skip-bigrams (distinct salt from bigrams)."""
    return hash_combine(a, (int(b) & 0xFFFFFFFF) ^ 0x517CC1B7)


def make_lut(
    allowed_bytes: bytes | str = (
        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
    ),
    *,
    case_fold: bool = False,
) -> np.ndarray:
    """Build a 256-entry uint8 normalization table (0 = separator, nonzero = kept byte)."""
    if isinstance(allowed_bytes, str):
        raw = allowed_bytes.encode("utf-8")
    else:
        raw = bytes(allowed_bytes)

    lut = np.zeros((256,), dtype=np.uint8)
    for b in raw:
        lut[b] = (b + 32) if (case_fold and 65 <= b <= 90) else b

    if case_fold:
        for b in range(65, 91):
            if lut[b + 32] != 0:
                lut[b] = b + 32
    return lut


def hash_token(text: str | bytes, lut: np.ndarray | None = None) -> int:
    """Compile-time helper: hash one token string/bytes through an optional LUT."""
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    if lut is not None:
        mapped = bytes(int(lut[b]) for b in raw if int(lut[b]) != 0)
        return fnv1a_bytes(mapped)
    return fnv1a_bytes(raw)


def hash_ngram(
    tokens: list[str | bytes] | tuple[str | bytes, ...],
    lut: np.ndarray | None = None,
) -> int:
    """Compile-time helper: hash a 1-, 2-, or 3-word phrase matching token_hash."""
    if not tokens:
        raise ValueError("tokens must be non-empty")
    acc = hash_token(tokens[0], lut=lut)
    for tok in tokens[1:]:
        acc = hash_combine(acc, hash_token(tok, lut=lut))
    return acc


def hash_skip_bigram(
    tok_a: str | bytes,
    tok_b: str | bytes,
    lut: np.ndarray | None = None,
) -> int:
    """Compile-time helper: hash an ordered skip-bigram (tok_a, tok_b)."""
    return hash_skip_bigram_ids(
        hash_token(tok_a, lut=lut),
        hash_token(tok_b, lut=lut),
    )


def build_sparse_table(
    entries: dict[int, dict[int, int] | list[tuple[int, int]]],
    out_dim: int,
    scale: np.ndarray | list[float] | float | None = None,
) -> dict[str, Any]:
    """Compile-time helper: build a sorted uint32 CSR lookup table dict."""
    if out_dim <= 0 or out_dim > 65535:
        raise ValueError(f"out_dim must be in 1..65535, got {out_dim}")

    norm_entries: dict[int, dict[int, int] | list[tuple[int, int]]] = {}
    for raw_k, row in entries.items():
        if isinstance(raw_k, bool):
            raise ValueError(f"Sparse table key must be an integer, got {raw_k!r}")
        ki = int(raw_k)
        if ki < 0 or ki > 0xFFFFFFFF:
            raise ValueError(
                f"Sparse table key {raw_k!r} out of uint32 range 0..4294967295"
            )
        norm_entries[ki] = row

    sorted_keys = sorted(norm_entries.keys())
    indptr = [0]
    cols: list[int] = []
    vals: list[int] = []

    for k in sorted_keys:
        row = norm_entries[k]
        pairs = list(row.items()) if isinstance(row, dict) else list(row)
        merged: dict[int, int] = {}
        for col_i, val_i in pairs:
            ci = int(col_i)
            if ci < 0 or ci >= out_dim:
                raise ValueError(f"Sparse table column {ci} out of range 0..{out_dim - 1}")
            merged[ci] = merged.get(ci, 0) + int(val_i)

        for ci in sorted(merged.keys()):
            vi = merged[ci]
            if vi == 0:
                continue
            if vi < -127 or vi > 127:
                raise ValueError(f"Sparse table int8 value {vi} out of range -127..127")
            cols.append(ci)
            vals.append(vi)
        indptr.append(len(cols))

    scale_arr: np.ndarray | None = None
    if scale is not None:
        if isinstance(scale, (int, float)):
            scale_arr = np.full((out_dim,), float(scale), dtype=np.float32)
        else:
            scale_arr = np.asarray(scale, dtype=np.float32).ravel()
            if scale_arr.shape[0] not in (1, out_dim):
                raise ValueError(
                    f"Scale length {scale_arr.shape[0]} != 1 or out_dim {out_dim}"
                )

    table: dict[str, Any] = {
        "keys": np.array(sorted_keys, dtype=np.uint32),
        "indptr": np.array(indptr, dtype=np.int32),
        "cols": np.array(cols, dtype=np.uint16),
        "vals": np.array(vals, dtype=np.int8),
        "out_dim": int(out_dim),
    }
    if scale_arr is not None:
        table["scale"] = scale_arr
    return table


# ---------------------------------------------------------------------------
# 5-Trit Ternary Packing & Unpacking
# ---------------------------------------------------------------------------

def pack_trits(arr: np.ndarray) -> np.ndarray:
    """Pack {-1, 0, +1} values at 5 trits per uint8 byte (0->0, +1->1, -1->2)."""
    raw = np.asarray(arr)
    if raw.size == 0:
        return np.zeros((0,), dtype=np.uint8)
    if not np.isin(raw, (-1, 0, 1)).all():
        bad = np.unique(raw[~np.isin(raw, (-1, 0, 1))])[:8]
        raise ValueError(f"Non-ternary entries in tensor: {bad.tolist()}")

    flat = (raw.astype(np.int16).ravel() % 3).astype(np.uint8)
    rem = (-len(flat)) % 5
    if rem:
        flat = np.pad(flat, (0, rem), constant_values=0)
    return (flat.reshape(-1, 5) * _POW3).sum(axis=1).astype(np.uint8)


def unpack_trits(buf: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack a 5-trit-per-byte uint8 buffer back to float32 in {-1, 0, +1}."""
    num_elems = math.prod(shape)
    if num_elems == 0:
        return np.zeros(shape, dtype=np.float32)
    digits = (((buf[:, None] // _POW3) % 3 + 1) % 3).astype(np.int8) - 1
    return digits.ravel()[:num_elems].reshape(shape).astype(np.float32)


# ---------------------------------------------------------------------------
# Front-End Byte Grid Encoder (Bit-Exact with engine.mjs)
# ---------------------------------------------------------------------------

def _split_raw_lines(raw: bytes) -> list[bytes]:
    lines: list[bytes] = []
    start = 0
    skip_lf = False
    for idx, b in enumerate(raw):
        if skip_lf and b == 10:
            start = idx + 1
            skip_lf = False
            continue
        skip_lf = False
        if b == 10 or b == 13:
            lines.append(raw[start:idx])
            start = idx + 1
            skip_lf = b == 13
    if start < len(raw):
        lines.append(raw[start:])
    return lines


def encode_byte_grid(
    text: str | bytes | bytearray,
    cols: int = DEFAULT_GRID_COLS,
    tab_width: int = DEFAULT_TAB_WIDTH,
) -> np.ndarray:
    """Encode raw UTF-8 text or bytes into a (L, cols) uint8 byte grid."""
    raw = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    if len(raw) == 0:
        return np.zeros((1, cols), dtype=np.uint8)

    lines = _split_raw_lines(raw)
    if not lines:
        return np.zeros((1, cols), dtype=np.uint8)

    grid = np.zeros((len(lines), cols), dtype=np.uint8)
    for r, line_bytes in enumerate(lines):
        if not line_bytes:
            continue
        if tab_width <= 0 or 9 not in line_bytes:
            clip = line_bytes[:cols]
            arr = np.frombuffer(clip, dtype=np.uint8)
            grid[r, : len(arr)] = np.where(arr == 0, 32, arr) if (0 in clip) else arr
            continue

        c = 0
        for b in line_bytes:
            if c >= cols:
                break
            if b == 9:
                pad = tab_width - (c % tab_width)
                end_c = min(cols, c + pad)
                grid[r, c:end_c] = 32
                c = end_c
            else:
                grid[r, c] = 32 if b == 0 else b
                c += 1
    return grid


# ---------------------------------------------------------------------------
# Pure Neural Elementwise & Tensor Helpers (Float32)
# ---------------------------------------------------------------------------

def _act_sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, np.float32(-30.0), np.float32(30.0))
    return (_F1 / (_F1 + np.exp(-clipped))).astype(np.float32)


def _act_tanh(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, np.float32(-15.0), np.float32(15.0))
    return np.tanh(clipped).astype(np.float32)


_ACT_FUNCS = {
    "linear": lambda x: x.astype(np.float32, copy=False),
    "relu": lambda x: np.maximum(x, _F0).astype(np.float32, copy=False),
    "sigmoid": _act_sigmoid,
    "tanh": _act_tanh,
    "clamp01": lambda x: np.clip(x, _F0, _F1).astype(np.float32),
    "step": lambda x: (x > _F0).astype(np.float32),
    "abs": lambda x: np.abs(x).astype(np.float32),
    "hard_tanh": lambda x: np.clip(x, np.float32(-1.0), _F1).astype(np.float32),
}


def _apply_act(x: np.ndarray, name: str) -> np.ndarray:
    fn = _ACT_FUNCS.get(name)
    if fn is None:
        raise ValueError(f"Unknown activation: {name}")
    return fn(x)


def _softmax_last(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp((x - m).astype(np.float32)).astype(np.float32)
    denom = np.sum(e, axis=-1, keepdims=True).astype(np.float32)
    return (e / denom).astype(np.float32)


def _l2_norm_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    sq = np.sum(x * x, axis=-1, keepdims=True).astype(np.float32)
    nonzero = sq > _F0
    denom = np.sqrt(sq + np.float32(eps)).astype(np.float32)
    return np.where(nonzero, (x / denom).astype(np.float32), _F0).astype(np.float32)


def _conv1d_cols(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    causal: bool = False,
) -> np.ndarray:
    """1D convolution along columns: x (N, C, D_in), w (K, D_in, D_out)."""
    n_lines, n_cols, _ = x.shape
    k_size, _, out_ch = w.shape
    if n_lines == 0 or n_cols == 0:
        return np.zeros((n_lines, n_cols, out_ch), dtype=np.float32)

    out = np.empty((n_lines, n_cols, out_ch), dtype=np.float32)
    if b is not None:
        out[:] = b
    else:
        out.fill(_F0)

    pad_l = (k_size - 1) if causal else ((k_size - 1) // 2)
    for k in range(k_size):
        wk = w[k]
        act_in = np.flatnonzero(np.any(wk != 0, axis=1))
        if len(act_in) == 0:
            continue
        sub_w = np.ascontiguousarray(wk[act_in])
        sub_x = x[:, :, act_in]
        shift = k - pad_l
        if shift == 0:
            out += sub_x @ sub_w
        elif shift < 0:
            off = -shift
            if off < n_cols:
                out[:, off:, :] += sub_x[:, : n_cols - off, :] @ sub_w
        else:
            off = shift
            if off < n_cols:
                out[:, : n_cols - off, :] += sub_x[:, off:, :] @ sub_w
    return out


def _slice_grid_cols(grid: np.ndarray, target_cols: int) -> np.ndarray:
    cur_cols = grid.shape[1]
    if cur_cols == target_cols:
        return grid
    if cur_cols > target_cols:
        return grid[:, :target_cols]
    out = np.zeros((grid.shape[0], target_cols), dtype=np.uint8)
    out[:, :cur_cols] = grid
    return out


def _compute_row_lens(grid: np.ndarray) -> np.ndarray:
    num_lines, width = grid.shape
    if num_lines == 0 or width == 0:
        return np.zeros((num_lines,), dtype=np.int32)
    col_pos = np.arange(1, width + 1, dtype=np.int32)[None, :]
    return np.max(np.where(grid != 0, col_pos, 0), axis=1).astype(np.int32)


def _write_regs(
    regs: np.ndarray,
    out_offset: int,
    out_dim: int,
    values: np.ndarray,
    residual: bool,
) -> None:
    if residual:
        regs[:, out_offset : out_offset + out_dim] += values
    else:
        regs[:, out_offset : out_offset + out_dim] = values


def _linear_act(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    act: str,
) -> np.ndarray:
    y = (x @ w).astype(np.float32)
    if b is not None:
        y = (y + b).astype(np.float32)
    return _apply_act(y, act)


# ---------------------------------------------------------------------------
# Block Primitive 1: byte_conv_prefix
# ---------------------------------------------------------------------------

def _infer_cell_dim(block: dict[str, Any], params: dict[str, np.ndarray]) -> int:
    if "fuse_w" in block:
        return int(params[block["fuse_w"]].shape[1])
    if "gate1_w" in block:
        return int(params[block["gate1_w"]].shape[1])
    d_e = int(params[block["tok_emb"]].shape[1])
    if "pre_conv_w" in block:
        return d_e + int(params[block["pre_conv_w"]].shape[2])
    return d_e


def _finish_bcp_line_mlp(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
    feat: np.ndarray,
) -> np.ndarray:
    if "mlp1_w" in block:
        feat = _linear_act(
            feat,
            params[block["mlp1_w"]],
            params[block["mlp1_b"]] if "mlp1_b" in block else None,
            block.get("mlp1_act", "relu"),
        )
    if "mlp2_w" in block:
        feat = _linear_act(
            feat,
            params[block["mlp2_w"]],
            params[block["mlp2_b"]] if "mlp2_b" in block else None,
            block.get("mlp2_act", "linear"),
        )
    for s0, s1 in block.get("sketch_slices", ()):
        feat[:, s0:s1] = _l2_norm_rows(feat[:, s0:s1])
    return feat


def _col_prefix(
    src: np.ndarray,
    w: np.ndarray,
    exclusive: bool,
    valid_f: np.ndarray | None,
) -> np.ndarray:
    raw_p = (src @ w).astype(np.float32)
    c = np.cumsum(raw_p, axis=1, dtype=np.float32)
    if exclusive:
        c = (c - raw_p).astype(np.float32)
    if valid_f is not None:
        c *= valid_f
    return c


def _compute_zero_bcp_pool_row(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
    d_cell: int,
) -> np.ndarray:
    """Compute the exact pooled line vector for an all-zero (blank) row."""
    parts: list[np.ndarray] = []
    if "col_sum_w" in block:
        w = params[block["col_sum_w"]]
        b = params[block["col_sum_b"]] if "col_sum_b" in block else None
        z = b.copy() if b is not None else np.zeros((w.shape[1],), dtype=np.float32)
        parts.append(_apply_act(z, block.get("col_sum_act", "linear")))
    if "col_max_w" in block:
        w = params[block["col_max_w"]]
        b = params[block["col_max_b"]] if "col_max_b" in block else None
        z = b.copy() if b is not None else np.zeros((w.shape[1],), dtype=np.float32)
        parts.append(_apply_act(z, block.get("col_max_act", "linear")))
    for bank in block.get("conv_banks", ()):
        parts.append(np.zeros((int(params[bank["w"]].shape[2]),), dtype=np.float32))
    if not parts:
        return np.zeros((d_cell,), dtype=np.float32)
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=-1)


def _pool_bcp_cells(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
    cells: np.ndarray,
    valid_f: np.ndarray | None,
    mask_pad: bool,
    active_cols: int,
    c_blk: int,
) -> np.ndarray:
    sub_parts: list[np.ndarray] = []
    has_pad_zero = mask_pad and active_cols < c_blk

    if "col_sum_w" in block:
        sums = np.sum(cells, axis=1, dtype=np.float32)
        s = _linear_act(
            sums,
            params[block["col_sum_w"]],
            params[block["col_sum_b"]] if "col_sum_b" in block else None,
            block.get("col_sum_act", "linear"),
        )
        sub_parts.append(s)

    if "col_max_w" in block:
        c_max = np.max(cells, axis=1).astype(np.float32)
        if has_pad_zero:
            c_max = np.maximum(c_max, _F0).astype(np.float32)
        m = _linear_act(
            c_max,
            params[block["col_max_w"]],
            params[block["col_max_b"]] if "col_max_b" in block else None,
            block.get("col_max_act", "linear"),
        )
        sub_parts.append(m)

    for bank in block.get("conv_banks", ()):
        pool_kind = bank.get("pool", "sum")
        if pool_kind not in _VALID_BANK_POOLS:
            raise ValueError(f"Unknown conv_bank pool: {pool_kind}")
        bw = params[bank["w"]]
        bb = params[bank["b"]] if "b" in bank else None
        bo = _conv1d_cols(cells, bw, bb, causal=bool(bank.get("causal", False)))
        bo = _apply_act(bo, bank.get("act", "relu"))
        if valid_f is not None:
            bo *= valid_f
        if pool_kind == "max":
            bp = np.max(bo, axis=1).astype(np.float32)
            if has_pad_zero:
                bp = np.maximum(bp, _F0).astype(np.float32)
        else:
            bp = np.sum(bo, axis=1, dtype=np.float32)
        sub_parts.append(bp)

    if not sub_parts:
        return np.sum(cells, axis=1, dtype=np.float32)
    if len(sub_parts) == 1:
        return sub_parts[0]
    return np.concatenate(sub_parts, axis=-1)


def _exec_byte_conv_prefix(
    block: dict[str, Any],
    mod: dict[str, Any],
    grid_full: np.ndarray,
    regs: np.ndarray,
    cell_bus: dict[str, np.ndarray],
) -> None:
    params = mod["params"]
    num_lines = grid_full.shape[0]
    c_blk = int(block.get("grid_cols", mod["manifest"]["grid_cols"]))
    out_offset = int(block.get("out_offset", 0))
    out_dim = int(block.get("out_dim", 0))
    residual = bool(block.get("residual", False))
    mask_pad = bool(block.get("mask_pad", True))
    cell_out_name = block.get("cell_out")

    if num_lines == 0:
        if cell_out_name:
            d_cell = _infer_cell_dim(block, params)
            cell_bus[cell_out_name] = np.zeros((0, c_blk, d_cell), dtype=np.float32)
        return

    grid = _slice_grid_cols(grid_full, c_blk)
    row_lens = _compute_row_lens(grid)
    nonblank = np.flatnonzero(row_lens > 0)
    max_col = int(row_lens[nonblank].max()) if len(nonblank) > 0 else 0

    tok_emb = params[block["tok_emb"]]
    vocab_size = tok_emb.shape[0]
    col_emb = params[block["col_emb"]] if "col_emb" in block else None

    if mask_pad and len(nonblank) == 0:
        d_cell = _infer_cell_dim(block, params)
        if cell_out_name:
            cell_bus[cell_out_name] = np.zeros((num_lines, c_blk, d_cell), dtype=np.float32)
        if out_dim > 0:
            zero_row = _compute_zero_bcp_pool_row(block, params, d_cell)
            pooled = np.broadcast_to(zero_row, (num_lines, len(zero_row))).copy()
            zeros_feat = _finish_bcp_line_mlp(block, params, pooled)
            _write_regs(regs, out_offset, out_dim, zeros_feat, residual)
        return

    if mask_pad:
        sub_grid = grid[nonblank, :max_col]
        valid_f = (sub_grid != 0)[:, :, None].astype(np.float32)
        active_cols = max_col
    else:
        sub_grid = grid
        valid_f = None
        active_cols = c_blk

    codes = np.minimum(sub_grid, vocab_size - 1) if vocab_size < 256 else sub_grid
    h = tok_emb[codes].astype(np.float32, copy=True)
    if col_emb is not None:
        h = (h + col_emb[None, :active_cols, :]).astype(np.float32)
    if valid_f is not None:
        h *= valid_f

    if "pre_conv_w" in block:
        pre_b = params[block["pre_conv_b"]] if "pre_conv_b" in block else None
        p = _conv1d_cols(
            h,
            params[block["pre_conv_w"]],
            pre_b,
            causal=bool(block.get("pre_conv_causal", False)),
        )
        p = _apply_act(p, block.get("pre_conv_act", "relu"))
        if valid_f is not None:
            p *= valid_f
        x1 = np.concatenate([h, p], axis=-1)
    else:
        x1 = h

    c1 = (
        _col_prefix(
            x1,
            params[block["pref1_w"]],
            bool(block.get("pref1_exclusive", True)),
            valid_f,
        )
        if "pref1_w" in block
        else None
    )

    g1 = None
    if "gate1_w" in block:
        gate_in = np.concatenate([x1, c1], axis=-1) if c1 is not None else x1
        g1 = _linear_act(
            gate_in,
            params[block["gate1_w"]],
            params[block["gate1_b"]] if "gate1_b" in block else None,
            block.get("gate1_act", "relu"),
        )
        if valid_f is not None:
            g1 *= valid_f

    c2 = (
        _col_prefix(
            g1 if g1 is not None else x1,
            params[block["pref2_w"]],
            bool(block.get("pref2_exclusive", False)),
            valid_f,
        )
        if "pref2_w" in block
        else None
    )

    if "fuse_w" in block:
        fuse_parts = [x1]
        if g1 is not None:
            fuse_parts.append(g1)
        if c2 is not None:
            fuse_parts.append(c2)
        fuse_in = np.concatenate(fuse_parts, axis=-1) if len(fuse_parts) > 1 else x1
        cells = _linear_act(
            fuse_in,
            params[block["fuse_w"]],
            params[block["fuse_b"]] if "fuse_b" in block else None,
            block.get("fuse_act", "relu"),
        )
        if valid_f is not None:
            cells *= valid_f
    else:
        cells = g1 if g1 is not None else x1

    if cell_out_name:
        if mask_pad:
            full_cells = np.zeros((num_lines, c_blk, cells.shape[2]), dtype=np.float32)
            full_cells[nonblank, :active_cols, :] = cells
            cell_bus[cell_out_name] = full_cells
        else:
            cell_bus[cell_out_name] = cells

    if out_dim <= 0:
        return

    sub_feat = _pool_bcp_cells(block, params, cells, valid_f, mask_pad, active_cols, c_blk)
    if mask_pad and len(nonblank) < num_lines:
        zero_row = _compute_zero_bcp_pool_row(block, params, cells.shape[2])
        pooled = np.broadcast_to(zero_row, (num_lines, sub_feat.shape[1])).copy()
        pooled[nonblank] = sub_feat
    else:
        pooled = sub_feat

    feat = _finish_bcp_line_mlp(block, params, pooled)
    _write_regs(regs, out_offset, out_dim, feat, residual)


# ---------------------------------------------------------------------------
# Block Primitive 2: sparse_assoc
# ---------------------------------------------------------------------------

def _compute_active_cell_mask(
    block: dict[str, Any],
    grid: np.ndarray,
    cell_bus: dict[str, np.ndarray],
) -> np.ndarray:
    active = grid != 0
    mask_bus = block.get("mask_bus")
    if mask_bus is not None:
        bus_arr = cell_bus[mask_bus]
        if bus_arr.shape[1] < grid.shape[1]:
            raise ValueError(
                f"mask_bus '{mask_bus}' width ({bus_arr.shape[1]}) is smaller than "
                f"block grid_cols ({grid.shape[1]})"
            )
        ch = int(block.get("mask_channel", 0))
        thr = np.float32(block.get("mask_threshold", 0.5))
        vals = bus_arr[:, : grid.shape[1], ch]
        cond = (vals <= thr) if bool(block.get("mask_invert", False)) else (vals > thr)
        active = active & cond
    return active


def _extract_token_hashes_per_line(
    u_grid: np.ndarray,
    max_tok_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-uint32 token run extraction and FNV-1a hashing."""
    num_lines, width = u_grid.shape
    line_offsets = np.zeros((num_lines + 1,), dtype=np.int32)
    if num_lines == 0 or width == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_u = np.zeros((0,), dtype=np.uint32)
        return empty_i, empty_u, line_offsets

    padded = np.zeros((num_lines, width + 2), dtype=np.uint8)
    padded[:, 1 : width + 1] = u_grid
    nz = (padded != 0).astype(np.int8)
    diff = nz[:, 1:] - nz[:, :-1]
    starts_r, starts_c = np.nonzero(diff == 1)
    _, ends_c = np.nonzero(diff == -1)

    n_tok = len(starts_r)
    if n_tok == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_u = np.zeros((0,), dtype=np.uint32)
        return empty_i, empty_u, line_offsets

    lengths = np.minimum(ends_c - starts_c, max_tok_len).astype(np.int32)
    max_actual = int(lengths.max())
    flat_u = u_grid.ravel()
    flat_starts = (starts_r * width + starts_c).astype(np.int32)

    hashes = np.full((n_tok,), FNV_OFFSET, dtype=np.uint32)
    with np.errstate(over="ignore"):
        for step in range(max_actual):
            alive = step < lengths
            idx = flat_starts[alive] + step
            b = flat_u[idx].astype(np.uint32)
            hashes[alive] = (hashes[alive] ^ b) * FNV_PRIME

    counts = np.bincount(starts_r, minlength=num_lines)
    np.cumsum(counts, out=line_offsets[1:])
    return starts_r.astype(np.int32), hashes, line_offsets


def _lookup_sparse_table(
    table: dict[str, Any],
    line_ids: np.ndarray,
    query_keys: np.ndarray,
    num_lines: int,
    reduce_mode: str,
) -> np.ndarray:
    """Sorted-key uint32 CSR lookup aggregated per line into (num_lines, out_dim)."""
    out_dim = int(table["out_dim"])
    out = np.zeros((num_lines, out_dim), dtype=np.float32)
    keys = table["keys"]
    if len(keys) == 0 or len(query_keys) == 0:
        return out

    pos = np.searchsorted(keys, query_keys)
    in_range = pos < len(keys)
    safe_pos = np.where(in_range, pos, 0)
    matched = in_range & (keys[safe_pos] == query_keys)
    hit_idx = np.flatnonzero(matched)
    if len(hit_idx) == 0:
        return out

    indptr = table["indptr"].tolist()
    cols_l = table["cols"].tolist()
    vals_l = table["vals"].tolist()
    scale_l = table["scale"].tolist()
    single_sc = len(scale_l) == 1
    sc0 = scale_l[0]

    hit_lines = line_ids[hit_idx].tolist()
    hit_rows = pos[hit_idx].tolist()

    if reduce_mode == "max":
        for ln, r in zip(hit_lines, hit_rows):
            for e in range(indptr[r], indptr[r + 1]):
                c = cols_l[e]
                v = vals_l[e] * (sc0 if single_sc else scale_l[c])
                if v > out[ln, c]:
                    out[ln, c] = v
        return out

    for ln, r in zip(hit_lines, hit_rows):
        for e in range(indptr[r], indptr[r + 1]):
            c = cols_l[e]
            out[ln, c] += vals_l[e] * (sc0 if single_sc else scale_l[c])
    if reduce_mode == "clamp01":
        np.clip(out, _F0, _F1, out=out)
    return out


def _accumulate_simhash(
    line_ids: np.ndarray,
    query_keys: np.ndarray,
    num_lines: int,
    simhash_dim: int,
) -> np.ndarray:
    """Bit-exact L2-normalized SimHash projection from uint32 keys."""
    out = np.zeros((num_lines, simhash_dim), dtype=np.float32)
    if len(query_keys) == 0 or num_lines == 0:
        return out

    with np.errstate(over="ignore"):
        h1 = query_keys.astype(np.uint32)
        h2 = ((h1 ^ SIMHASH_MIX_XOR) * SIMHASH_MIX_MUL).astype(np.uint32)

    k1 = min(simhash_dim, 32)
    shifts1 = np.arange(k1, dtype=np.uint32)[None, :]
    bits1 = np.where(((h1[:, None] >> shifts1) & np.uint32(1)) != 0, _F1, np.float32(-1.0))

    if simhash_dim > 32:
        k2 = simhash_dim - 32
        shifts2 = np.arange(k2, dtype=np.uint32)[None, :]
        bits2 = np.where(
            ((h2[:, None] >> shifts2) & np.uint32(1)) != 0, _F1, np.float32(-1.0)
        )
        bits = np.concatenate([bits1, bits2], axis=1)
    else:
        bits = bits1

    np.add.at(out, line_ids, bits)
    return _l2_norm_rows(out)


def _write_hash_outputs(
    block: dict[str, Any],
    mod: dict[str, Any],
    all_lines: np.ndarray,
    all_keys: np.ndarray,
    num_lines: int,
    regs: np.ndarray,
) -> None:
    params = mod["params"]
    out_offset = int(block.get("out_offset", 0))
    out_dim = int(block["out_dim"])
    residual = bool(block.get("residual", False))
    reduce_mode = block.get("reduce", "sum")
    if reduce_mode not in _VALID_REDUCES:
        raise ValueError(f"Unknown sparse_assoc reduce mode: {reduce_mode}")
    simhash_dim = int(block.get("simhash_dim", 0))
    if simhash_dim < 0 or simhash_dim > MAX_SIMHASH_DIM:
        raise ValueError(f"simhash_dim must be in 0..{MAX_SIMHASH_DIM}, got {simhash_dim}")

    parts: list[np.ndarray] = []
    if "table" in block:
        table = mod["sparse_tables"][block["table"]]
        tbl_out = _lookup_sparse_table(table, all_lines, all_keys, num_lines, reduce_mode)
        if "out_b" in block:
            tbl_out = (tbl_out + params[block["out_b"]]).astype(np.float32)
        tbl_out = _apply_act(tbl_out, block.get("out_act", "linear"))
        parts.append(tbl_out)
    if simhash_dim > 0:
        parts.append(_accumulate_simhash(all_lines, all_keys, num_lines, simhash_dim))

    if len(parts) == 1:
        y = parts[0]
    elif len(parts) > 1:
        y = np.concatenate(parts, axis=-1)
    else:
        y = np.zeros((num_lines, out_dim), dtype=np.float32)

    _write_regs(regs, out_offset, out_dim, y, residual)


def _exec_feature_assoc(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
    regs: np.ndarray,
) -> None:
    in_offset = int(block.get("in_offset", 0))
    in_dim = int(block["in_dim"])
    out_offset = int(block.get("out_offset", 0))
    out_dim = int(block["out_dim"])
    residual = bool(block.get("residual", False))

    x = regs[:, in_offset : in_offset + in_dim]
    if "key_w" in block:
        h = _linear_act(
            x,
            params[block["key_w"]],
            params[block["key_b"]] if "key_b" in block else None,
            block.get("key_act", "relu"),
        )
    else:
        h = x

    if "val_w" in block:
        y = _linear_act(
            h,
            params[block["val_w"]],
            params[block["val_b"]] if "val_b" in block else None,
            block.get("out_act", "linear"),
        )
    else:
        y = h

    if "gate_w" in block:
        g = _linear_act(
            x,
            params[block["gate_w"]],
            params[block["gate_b"]] if "gate_b" in block else None,
            block.get("gate_act", "clamp01"),
        )
        y = (y * g).astype(np.float32)

    _write_regs(regs, out_offset, out_dim, y, residual)


def _append_bigrams(
    tok_lines: np.ndarray,
    tok_hashes: np.ndarray,
    q_lines: list[np.ndarray],
    q_keys: list[np.ndarray],
) -> None:
    if len(tok_hashes) < 2:
        return
    same = tok_lines[:-1] == tok_lines[1:]
    if not np.any(same):
        return
    a = tok_hashes[:-1][same]
    b = tok_hashes[1:][same]
    bi = (((a ^ HASH_COMBINE_SALT) * FNV_PRIME) ^ b) * FNV_PRIME
    q_lines.append(tok_lines[:-1][same])
    q_keys.append(bi.astype(np.uint32))


def _append_trigrams(
    tok_lines: np.ndarray,
    tok_hashes: np.ndarray,
    q_lines: list[np.ndarray],
    q_keys: list[np.ndarray],
) -> None:
    if len(tok_hashes) < 3:
        return
    same3 = (tok_lines[:-2] == tok_lines[1:-1]) & (tok_lines[:-2] == tok_lines[2:])
    if not np.any(same3):
        return
    a = tok_hashes[:-2][same3]
    b = tok_hashes[1:-1][same3]
    c = tok_hashes[2:][same3]
    ab = (((a ^ HASH_COMBINE_SALT) * FNV_PRIME) ^ b) * FNV_PRIME
    tri = (((ab ^ HASH_COMBINE_SALT) * FNV_PRIME) ^ c) * FNV_PRIME
    q_lines.append(tok_lines[:-2][same3])
    q_keys.append(tri.astype(np.uint32))


def _append_skip_bigrams(
    tok_lines: np.ndarray,
    tok_hashes: np.ndarray,
    skip_win: int,
    q_lines: list[np.ndarray],
    q_keys: list[np.ndarray],
) -> None:
    n_tok = len(tok_hashes)
    if skip_win <= 0 or n_tok < 2:
        return
    for gap in range(1, min(skip_win + 1, n_tok)):
        same_g = tok_lines[:-gap] == tok_lines[gap:]
        if not np.any(same_g):
            continue
        a = tok_hashes[:-gap][same_g]
        b = tok_hashes[gap:][same_g] ^ SKIP_BIGRAM_SALT
        sb = (((a ^ HASH_COMBINE_SALT) * FNV_PRIME) ^ b) * FNV_PRIME
        q_lines.append(tok_lines[:-gap][same_g])
        q_keys.append(sb.astype(np.uint32))


def _collect_token_ngrams(
    tok_lines: np.ndarray,
    tok_hashes: np.ndarray,
    ngram_orders: list[int],
    skip_win: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(tok_hashes) == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.uint32)

    q_lines: list[np.ndarray] = []
    q_keys: list[np.ndarray] = []

    if 1 in ngram_orders:
        q_lines.append(tok_lines)
        q_keys.append(tok_hashes)

    with np.errstate(over="ignore"):
        if 2 in ngram_orders:
            _append_bigrams(tok_lines, tok_hashes, q_lines, q_keys)
        if 3 in ngram_orders:
            _append_trigrams(tok_lines, tok_hashes, q_lines, q_keys)
        _append_skip_bigrams(tok_lines, tok_hashes, skip_win, q_lines, q_keys)

    if not q_keys:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.uint32)
    return np.concatenate(q_lines), np.concatenate(q_keys)


def _select_line_keys(
    tok_list: list[int],
    s0: int,
    s1: int,
    select: str,
    num_keys: int,
    num_buckets: int,
) -> list[int]:
    cnt = s1 - s0
    if select == "last":
        start_k = s1 - num_keys if cnt > num_keys else s0
        return [(tok_list[idx] % num_buckets) + 1 for idx in range(start_k, s1)]

    if select == "unique_first":
        chosen: list[int] = []
        seen: set[int] = set()
        for idx in range(s0, s1):
            bk = (tok_list[idx] % num_buckets) + 1
            if bk not in seen:
                seen.add(bk)
                chosen.append(bk)
                if len(chosen) >= num_keys:
                    break
        return chosen

    end_k = s0 + num_keys if cnt > num_keys else s1
    return [(tok_list[idx] % num_buckets) + 1 for idx in range(s0, end_k)]


def _exec_key_hash(
    block: dict[str, Any],
    mod: dict[str, Any],
    grid: np.ndarray,
    active: np.ndarray,
    regs: np.ndarray,
) -> None:
    num_lines = grid.shape[0]
    lut = mod["luts"][block["lut"]]
    u_grid = np.where(active, lut[grid], np.uint8(0))
    max_tok_len = int(block.get("max_tok_len", 64))
    _, tok_hashes, line_offsets = _extract_token_hashes_per_line(u_grid, max_tok_len)

    num_keys = int(block.get("num_keys", 1))
    num_buckets = int(block.get("num_buckets", 65536))
    if num_buckets < 1 or num_buckets > MAX_KEY_BUCKETS:
        raise ValueError(f"num_buckets must be in 1..{MAX_KEY_BUCKETS}, got {num_buckets}")
    select = block.get("select", "first")
    if select not in _VALID_SELECTS:
        raise ValueError(f"Unknown key_hash select mode: {select}")
    emit_count = bool(block.get("emit_count", False))
    has_cmp = "compare_in_offset" in block and "compare_in_dim" in block
    cmp_off = int(block.get("compare_in_offset", 0))
    cmp_dim = int(block.get("compare_in_dim", 0))
    out_offset = int(block.get("out_offset", 0))
    out_dim = int(block["out_dim"])

    out = np.zeros((num_lines, out_dim), dtype=np.float32)
    tok_list = tok_hashes.tolist()
    off_list = line_offsets.tolist()
    refs_list = (
        regs[:, cmp_off : cmp_off + cmp_dim].tolist()
        if (has_cmp and cmp_dim > 0)
        else None
    )

    for ln in range(num_lines):
        s0 = off_list[ln]
        s1 = off_list[ln + 1]
        cnt = s1 - s0
        if cnt == 0:
            continue

        chosen = _select_line_keys(tok_list, s0, s1, select, num_keys, num_buckets)
        for k_i, bk in enumerate(chosen):
            out[ln, k_i] = bk

        col_cursor = num_keys
        if emit_count:
            out[ln, col_cursor] = cnt
            col_cursor += 1

        if has_cmp:
            matched_any = 0.0
            if chosen and refs_list is not None:
                refs = refs_list[ln]
                if any(
                    rv > 0.5 and abs(float(np.float32(bk)) - rv) < 0.5
                    for bk in chosen
                    for rv in refs
                ):
                    matched_any = 1.0
            out[ln, col_cursor] = matched_any

    _write_regs(regs, out_offset, out_dim, out, bool(block.get("residual", False)))


def _exec_sparse_assoc(
    block: dict[str, Any],
    mod: dict[str, Any],
    grid_full: np.ndarray,
    regs: np.ndarray,
    cell_bus: dict[str, np.ndarray],
) -> None:
    num_lines = grid_full.shape[0]
    if num_lines == 0:
        return

    mode = block["mode"]
    if mode == "feature_assoc":
        _exec_feature_assoc(block, mod["params"], regs)
        return

    c_blk = int(block.get("grid_cols", mod["manifest"]["grid_cols"]))
    grid = _slice_grid_cols(grid_full, c_blk)
    active = _compute_active_cell_mask(block, grid, cell_bus)

    if mode == "token_hash":
        lut = mod["luts"][block["lut"]]
        u_grid = np.where(active, lut[grid], np.uint8(0))
        max_tok_len = int(block.get("max_tok_len", 64))
        tok_lines, tok_hashes, _ = _extract_token_hashes_per_line(u_grid, max_tok_len)
        ngram_orders = [int(o) for o in block.get("ngram_orders", [1])]
        skip_win = int(block.get("skip_bigram_window", 0))
        all_lines, all_keys = _collect_token_ngrams(
            tok_lines, tok_hashes, ngram_orders, skip_win
        )
        _write_hash_outputs(block, mod, all_lines, all_keys, num_lines, regs)
        return

    if mode == "byte_ngram":
        if "lut" in block:
            lut = mod["luts"][block["lut"]]
            u_grid = np.where(active, lut[grid], np.uint8(0))
            valid_mask = u_grid != 0
        else:
            u_grid = np.where(active, grid, np.uint8(0))
            valid_mask = active

        ngram_lens = [int(w) for w in block.get("ngram_lens", [3])]
        require_contig = bool(block.get("require_contiguous", True))
        q_lines: list[np.ndarray] = []
        q_keys: list[np.ndarray] = []

        with np.errstate(over="ignore"):
            for w in ngram_lens:
                if w <= 0 or w > c_blk:
                    continue
                span = c_blk - w + 1
                win_valid = valid_mask[:, :span].copy()
                h = np.full((num_lines, span), FNV_OFFSET, dtype=np.uint32)
                for step in range(w):
                    col_slice = u_grid[:, step : step + span].astype(np.uint32)
                    h = (h ^ col_slice) * FNV_PRIME
                    if require_contig and step > 0:
                        win_valid &= valid_mask[:, step : step + span]
                rows_idx, cols_idx = np.nonzero(win_valid)
                if len(rows_idx) > 0:
                    q_lines.append(rows_idx.astype(np.int32))
                    q_keys.append(h[rows_idx, cols_idx].astype(np.uint32))

        if q_keys:
            all_lines = np.concatenate(q_lines)
            all_keys = np.concatenate(q_keys)
        else:
            all_lines = np.zeros((0,), dtype=np.int32)
            all_keys = np.zeros((0,), dtype=np.uint32)
        _write_hash_outputs(block, mod, all_lines, all_keys, num_lines, regs)
        return

    if mode == "key_hash":
        _exec_key_hash(block, mod, grid, active, regs)
        return

    raise ValueError(f"Unknown sparse_assoc mode: {mode}")


# ---------------------------------------------------------------------------
# Block Primitive 3: looped_state
# ---------------------------------------------------------------------------

def _read_slot_features_into(
    slot_mem: np.ndarray,
    r_keys: list[int] | None,
    num_slots: int,
    slot_dim: int,
    read_reduce: str,
    slot_summary: list[str],
    summary_cache: np.ndarray,
    slot_dirty: bool,
    dst: np.ndarray,
) -> bool:
    off = 0
    if r_keys:
        if read_reduce == "concat":
            for k in r_keys:
                dst[off : off + slot_dim] = (
                    slot_mem[(k - 1) % num_slots] if k > 0 else _F0
                )
                off += slot_dim
        elif read_reduce == "sum":
            seg = dst[off : off + slot_dim]
            seg.fill(_F0)
            for k in r_keys:
                if k > 0:
                    seg += slot_mem[(k - 1) % num_slots]
            off += slot_dim
        else:
            seg = dst[off : off + slot_dim]
            seg.fill(_F0)
            first = True
            for k in r_keys:
                if k <= 0:
                    continue
                row = slot_mem[(k - 1) % num_slots]
                if first:
                    seg[:] = row
                    first = False
                else:
                    np.maximum(seg, row, out=seg)
            off += slot_dim

    if slot_summary:
        if slot_dirty:
            s_off = 0
            for stat in slot_summary:
                if stat == "sum":
                    np.sum(slot_mem, axis=0, out=summary_cache[s_off : s_off + slot_dim])
                elif stat == "max":
                    np.max(slot_mem, axis=0, out=summary_cache[s_off : s_off + slot_dim])
                elif stat == "nonzero_count":
                    summary_cache[s_off : s_off + slot_dim] = np.count_nonzero(
                        slot_mem > _F05, axis=0
                    )
                else:
                    raise ValueError(f"Unknown slot_summary stat: {stat}")
                s_off += slot_dim
            slot_dirty = False
        dst[off : off + len(summary_cache)] = summary_cache
    return slot_dirty


def _prepare_slots_spec(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
) -> dict[str, Any] | None:
    cfg = block.get("slots")
    if cfg is None or int(cfg.get("num_slots", 0)) <= 0:
        return None

    num_slots = int(cfg["num_slots"])
    slot_dim = int(cfg["slot_dim"])
    read_key_regs = [int(i) for i in cfg.get("read_key_regs", ())]
    read_reduce = cfg.get("read_reduce", "max")
    if read_reduce not in _VALID_READ_REDUCES:
        raise ValueError(f"Unknown slot read_reduce: {read_reduce}")
    slot_mode = cfg.get("slot_mode", "accumulate")
    if slot_mode not in _VALID_SLOT_MODES:
        raise ValueError(f"Unknown slot_mode: {slot_mode}")
    slot_summary = list(cfg.get("slot_summary", ["sum", "max"]))
    write_key_regs = [int(i) for i in cfg.get("write_key_regs", ())]

    sk_w = params[cfg["slot_keep_w"]] if "slot_keep_w" in cfg else None
    sk_b = params[cfg["slot_keep_b"]] if "slot_keep_b" in cfg else None
    sk_act = cfg.get("slot_keep_act", "clamp01")
    sk_w_nz = sk_w is not None and bool(np.any(sk_w != 0))
    sk_const = (
        _apply_act(
            sk_b.copy() if sk_b is not None else np.zeros((sk_w.shape[1],), dtype=np.float32),
            sk_act,
        )
        if (sk_w is not None and not sk_w_nz)
        else None
    )

    read_dim = (
        (len(read_key_regs) * slot_dim if read_reduce == "concat" else slot_dim)
        if read_key_regs
        else 0
    )
    return {
        "num_slots": num_slots,
        "slot_dim": slot_dim,
        "read_key_regs": read_key_regs,
        "read_reduce": read_reduce,
        "slot_summary": slot_summary,
        "write_key_regs": write_key_regs,
        "slot_mode": slot_mode,
        "slot_min": np.float32(cfg["slot_min"]) if cfg.get("slot_min") is not None else None,
        "slot_max": np.float32(cfg["slot_max"]) if cfg.get("slot_max") is not None else None,
        "sk_w": sk_w,
        "sk_b": sk_b,
        "sk_act": sk_act,
        "sk_w_nz": sk_w_nz,
        "sk_const": sk_const,
        "sk_const_is_one": sk_const is not None and bool(np.all(sk_const == _F1)),
        "sv_w": params[cfg["slot_val_w"]] if "slot_val_w" in cfg else None,
        "sv_b": params[cfg["slot_val_b"]] if "slot_val_b" in cfg else None,
        "sv_act": cfg.get("slot_val_act", "relu"),
        "sg_w": params[cfg["slot_gate_w"]] if "slot_gate_w" in cfg else None,
        "sg_b": params[cfg["slot_gate_b"]] if "slot_gate_b" in cfg else None,
        "sg_act": cfg.get("slot_gate_act", "clamp01"),
        "m_dim": read_dim + len(slot_summary) * slot_dim,
    }


def _update_slots_step(
    spec: dict[str, Any],
    slot_mem: np.ndarray,
    h_t: np.ndarray,
    w_kt: list[int] | None,
) -> bool:
    mutated = False
    if spec["sk_w_nz"] and spec["sk_w"] is not None:
        sk = h_t @ spec["sk_w"]
        if spec["sk_b"] is not None:
            sk += spec["sk_b"]
        sk = _apply_act(sk, spec["sk_act"])
        if not np.all(sk == _F1):
            slot_mem *= sk
            mutated = True
    elif spec["sk_const"] is not None and not spec["sk_const_is_one"]:
        slot_mem *= spec["sk_const"]
        mutated = True

    sv_w = spec["sv_w"]
    if w_kt is None or sv_w is None or not any(k > 0 for k in w_kt):
        return mutated

    w_val = h_t @ sv_w
    if spec["sv_b"] is not None:
        w_val += spec["sv_b"]
    w_val = _apply_act(w_val, spec["sv_act"])

    sg_w = spec["sg_w"]
    if sg_w is not None:
        w_gate = h_t @ sg_w
        if spec["sg_b"] is not None:
            w_gate += spec["sg_b"]
        w_gate = _apply_act(w_gate, spec["sg_act"])
        gv = w_gate * w_val
    else:
        w_gate = _F1
        gv = w_val

    num_slots = spec["num_slots"]
    slot_mode = spec["slot_mode"]
    slot_min = spec["slot_min"]
    slot_max = spec["slot_max"]

    for k in w_kt:
        if k <= 0:
            continue
        row = slot_mem[(k - 1) % num_slots]
        if slot_mode == "max":
            np.maximum(row, gv, out=row)
        elif slot_mode == "overwrite":
            row[:] = row * (_F1 - w_gate) + gv
        else:
            row += gv
        if slot_min is not None or slot_max is not None:
            np.clip(row, slot_min, slot_max, out=row)
        mutated = True
    return mutated


def _compute_looped_hidden(
    x_row: np.ndarray,
    state: np.ndarray,
    m_prev: np.ndarray,
    h_cfg: dict[str, Any],
    xh_row: np.ndarray | None,
    cell_in_buf: np.ndarray | None,
) -> np.ndarray:
    if h_cfg["h_w"] is not None and xh_row is not None:
        h_t = xh_row.copy()
        if h_cfg["has_h_s"] and h_cfg["h_w_s"] is not None:
            h_t += state @ h_cfg["h_w_s"]
        if h_cfg["has_h_m"] and h_cfg["h_w_m"] is not None:
            h_t += m_prev @ h_cfg["h_w_m"]
        return _apply_act(h_t, h_cfg["h_act"])
    assert cell_in_buf is not None
    in_dim = h_cfg["in_dim"]
    state_dim = h_cfg["state_dim"]
    m_dim = h_cfg["m_dim"]
    cell_in_buf[:in_dim] = x_row
    if state_dim > 0:
        cell_in_buf[in_dim : in_dim + state_dim] = state
    if m_dim > 0:
        cell_in_buf[in_dim + state_dim :] = m_prev
    return cell_in_buf


def _advance_looped_state(
    state: np.ndarray,
    h_t: np.ndarray,
    gate_cfg: dict[str, Any],
) -> None:
    if gate_cfg["state_dim"] <= 0:
        return
    keep_w = gate_cfg["keep_w"]
    g_keep = (
        _linear_act(h_t, keep_w, gate_cfg["keep_b"], gate_cfg["keep_act"])
        if gate_cfg["keep_w_nz"] and keep_w is not None
        else gate_cfg["keep_const"]
    )
    upd_w = gate_cfg["upd_w"]
    u_t = (
        _linear_act(h_t, upd_w, gate_cfg["upd_b"], gate_cfg["upd_act"])
        if gate_cfg["upd_w_nz"] and upd_w is not None
        else gate_cfg["upd_const"]
    )
    state *= g_keep
    state += u_t
    if gate_cfg["state_min"] is not None or gate_cfg["state_max"] is not None:
        np.clip(state, gate_cfg["state_min"], gate_cfg["state_max"], out=state)


def _step_looped_line(
    t: int,
    x_all: np.ndarray,
    xh_all: np.ndarray | None,
    r_keys_all: list[list[int]] | None,
    w_keys_all: list[list[int]] | None,
    state: np.ndarray,
    slot_mem: np.ndarray | None,
    summary_cache: np.ndarray,
    slot_dirty: bool,
    m_prev: np.ndarray,
    m_post: np.ndarray,
    cell_in_buf: np.ndarray | None,
    out_row: np.ndarray,
    spec: dict[str, Any] | None,
    h_cfg: dict[str, Any],
    gate_cfg: dict[str, Any],
    out_slices: list[tuple[str, int, int]],
    need_m_prev: bool,
    need_m_post: bool,
) -> bool:
    r_kt = r_keys_all[t] if r_keys_all is not None else None
    if need_m_prev and slot_mem is not None and spec is not None:
        slot_dirty = _read_slot_features_into(
            slot_mem, r_kt, spec["num_slots"], spec["slot_dim"],
            spec["read_reduce"], spec["slot_summary"], summary_cache, slot_dirty, m_prev,
        )
    xh_row = xh_all[t] if xh_all is not None else None
    h_t = _compute_looped_hidden(x_all[t], state, m_prev, h_cfg, xh_row, cell_in_buf)
    if spec is not None and slot_mem is not None:
        w_kt = w_keys_all[t] if w_keys_all is not None else None
        mutated = _update_slots_step(spec, slot_mem, h_t, w_kt)
        slot_dirty = slot_dirty or mutated
        if need_m_post and not mutated and need_m_prev:
            m_post[:] = m_prev
        elif need_m_post:
            slot_dirty = _read_slot_features_into(
                slot_mem, r_kt, spec["num_slots"], spec["slot_dim"],
                spec["read_reduce"], spec["slot_summary"], summary_cache, slot_dirty, m_post,
            )
    _advance_looped_state(state, h_t, gate_cfg)
    src_vals = {
        "x": x_all[t], "state": state, "m_prev": m_prev, "m_post": m_post, "h": h_t,
    }
    for src, s0, s1 in out_slices:
        out_row[s0:s1] = src_vals[src]
    return slot_dirty


def _exec_looped_state(
    block: dict[str, Any],
    mod: dict[str, Any],
    regs: np.ndarray,
) -> None:
    num_lines = regs.shape[0]
    if num_lines == 0:
        return

    params = mod["params"]
    in_offset = int(block.get("in_offset", 0))
    in_dim = int(block["in_dim"])
    out_offset = int(block.get("out_offset", 0))
    out_dim = int(block["out_dim"])
    residual = bool(block.get("residual", False))
    state_dim = int(block.get("state_dim", 0))
    direction = block.get("direction", "forward")
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(f"Unknown looped_state direction: {direction}")
    num_passes = int(block.get("num_passes", 1))
    if num_passes < 1 or num_passes > MAX_LOOP_PASSES:
        raise ValueError(f"num_passes must be in 1..{MAX_LOOP_PASSES}, got {num_passes}")
    carry = bool(block.get("carry_state_across_passes", False))

    init_state = (
        params[block["init_state"]].astype(np.float32, copy=True)
        if "init_state" in block
        else np.zeros((state_dim,), dtype=np.float32)
    )
    state_min = np.float32(block["state_min"]) if block.get("state_min") is not None else None
    state_max = np.float32(block["state_max"]) if block.get("state_max") is not None else None

    h_w = params[block["h_w"]] if "h_w" in block else None
    h_b = params[block["h_b"]] if "h_b" in block else None
    h_act = block.get("h_act", "relu")

    keep_w = params[block["keep_w"]] if "keep_w" in block else None
    keep_b = params[block["keep_b"]] if "keep_b" in block else None
    keep_act = block.get("keep_act", "clamp01")
    keep_w_nz = keep_w is not None and bool(np.any(keep_w != 0))
    keep_const = (
        _apply_act(
            keep_b.copy() if keep_b is not None else np.zeros((keep_w.shape[1],), dtype=np.float32),
            keep_act,
        )
        if (keep_w is not None and not keep_w_nz)
        else _F1
    )

    upd_w = params[block["upd_w"]] if "upd_w" in block else None
    upd_b = params[block["upd_b"]] if "upd_b" in block else None
    upd_act = block.get("upd_act", "linear")
    upd_w_nz = upd_w is not None and bool(np.any(upd_w != 0))
    upd_const = (
        _apply_act(
            upd_b.copy() if upd_b is not None else np.zeros((upd_w.shape[1],), dtype=np.float32),
            upd_act,
        )
        if (upd_w is not None and not upd_w_nz)
        else _F0
    )

    out_w = params[block["out_w"]] if "out_w" in block else None
    out_b = params[block["out_b"]] if "out_b" in block else None
    out_act = block.get("out_act", "linear")

    spec = _prepare_slots_spec(block, params)
    has_slots = spec is not None
    m_dim = spec["m_dim"] if spec is not None else 0

    default_sources = ["state", "m_post"] if has_slots else ["state"]
    out_sources = list(block.get("out_sources", default_sources))
    h_dim = int(h_w.shape[1]) if h_w is not None else (in_dim + state_dim + m_dim)

    if h_w is not None:
        h_w_x = np.ascontiguousarray(h_w[:in_dim])
        h_w_s = np.ascontiguousarray(h_w[in_dim : in_dim + state_dim])
        h_w_m = np.ascontiguousarray(h_w[in_dim + state_dim :])
        has_h_s = state_dim > 0 and bool(np.any(h_w_s != 0))
        has_h_m = m_dim > 0 and bool(np.any(h_w_m != 0))
    else:
        h_w_x = h_w_s = h_w_m = None
        has_h_s = state_dim > 0
        has_h_m = m_dim > 0

    need_m_prev = has_slots and (has_h_m or ("m_prev" in out_sources) or (h_w is None))
    need_m_post = has_slots and ("m_post" in out_sources)

    src_dims = {
        "x": in_dim,
        "state": state_dim,
        "m_prev": m_dim,
        "m_post": m_dim,
        "h": h_dim,
    }
    out_slices: list[tuple[str, int, int]] = []
    out_in_dim = 0
    for src in out_sources:
        if src not in src_dims:
            raise ValueError(f"Unknown out_source: {src}")
        d = src_dims[src]
        if d > 0:
            out_slices.append((src, out_in_dim, out_in_dim + d))
            out_in_dim += d

    steps = range(num_lines) if direction == "forward" else range(num_lines - 1, -1, -1)
    state = init_state.copy()
    slot_mem = (
        np.zeros((spec["num_slots"], spec["slot_dim"]), dtype=np.float32)
        if spec is not None
        else None
    )
    summary_cache = (
        np.zeros((len(spec["slot_summary"]) * spec["slot_dim"],), dtype=np.float32)
        if spec is not None
        else np.zeros((0,), dtype=np.float32)
    )
    slot_dirty = True
    m_prev = np.zeros((m_dim,), dtype=np.float32)
    m_post = np.zeros((m_dim,), dtype=np.float32)
    cell_in_buf = np.empty((in_dim + state_dim + m_dim,), dtype=np.float32) if h_w is None else None
    out_in_all = np.empty((num_lines, out_in_dim), dtype=np.float32)

    for p_idx in range(num_passes):
        if p_idx > 0 and not carry:
            state[:] = init_state
            if slot_mem is not None:
                slot_mem.fill(_F0)
                slot_dirty = True

        x_all = regs[:, in_offset : in_offset + in_dim]
        xh_all = None
        if h_w is not None and h_w_x is not None:
            xh_all = x_all @ h_w_x
            if h_b is not None:
                xh_all += h_b

        r_keys_all = (
            np.floor(x_all[:, spec["read_key_regs"]].astype(np.float64) + 0.5)
            .astype(np.int32)
            .tolist()
            if (spec is not None and spec["read_key_regs"])
            else None
        )
        w_keys_all = (
            np.floor(x_all[:, spec["write_key_regs"]].astype(np.float64) + 0.5)
            .astype(np.int32)
            .tolist()
            if (spec is not None and spec["write_key_regs"] and spec["sv_w"] is not None)
            else None
        )

        h_cfg = {
            "h_w": h_w,
            "h_w_s": h_w_s,
            "h_w_m": h_w_m,
            "has_h_s": has_h_s,
            "has_h_m": has_h_m,
            "h_act": h_act,
            "in_dim": in_dim,
            "state_dim": state_dim,
            "m_dim": m_dim,
        }
        gate_cfg = {
            "state_dim": state_dim,
            "keep_w": keep_w,
            "keep_b": keep_b,
            "keep_act": keep_act,
            "keep_w_nz": keep_w_nz,
            "keep_const": keep_const,
            "upd_w": upd_w,
            "upd_b": upd_b,
            "upd_act": upd_act,
            "upd_w_nz": upd_w_nz,
            "upd_const": upd_const,
            "state_min": state_min,
            "state_max": state_max,
        }
        for t in steps:
            slot_dirty = _step_looped_line(
                t, x_all, xh_all, r_keys_all, w_keys_all,
                state, slot_mem, summary_cache, slot_dirty, m_prev, m_post,
                cell_in_buf, out_in_all[t], spec, h_cfg, gate_cfg,
                out_slices, need_m_prev, need_m_post,
            )

        pass_out = (
            _linear_act(out_in_all, out_w, out_b, out_act)
            if out_w is not None
            else out_in_all
        )
        _write_regs(regs, out_offset, out_dim, pass_out, residual)


# ---------------------------------------------------------------------------
# Block Primitive 4: banded_attn_readout
# ---------------------------------------------------------------------------

def _exec_banded_attention(
    block: dict[str, Any],
    params: dict[str, np.ndarray],
    regs: np.ndarray,
    in_offset: int,
    in_dim: int,
    out_offset: int,
    out_dim: int,
    residual: bool,
) -> None:
    num_lines = regs.shape[0]
    x = regs[:, in_offset : in_offset + in_dim]
    num_heads = int(block["num_heads"])
    radius = int(block.get("radius", 16))
    win = 2 * radius + 1

    wv = params[block["wv"]]
    wo = params[block["wo"]]
    b_rel = params[block["b_rel"]]
    b_sink = params[block["b_sink"]]

    val_dim = wv.shape[1] // num_heads
    v_raw = (x @ wv).astype(np.float32)
    v_proj = v_raw.reshape(num_lines, num_heads, val_dim).transpose(1, 0, 2)

    has_qk = ("wq" in block) and ("wk" in block)
    if has_qk:
        wq = params[block["wq"]]
        wk = params[block["wk"]]
        head_dim = wq.shape[1] // num_heads
        inv_scale = np.float32(1.0 / math.sqrt(float(head_dim)))
        q_proj = (
            ((x @ wq).astype(np.float32) * inv_scale)
            .reshape(num_lines, num_heads, head_dim)
            .transpose(1, 0, 2)
        )
        k_proj = (
            (x @ wk).astype(np.float32)
            .reshape(num_lines, num_heads, head_dim)
            .transpose(1, 0, 2)
        )
    else:
        q_proj = k_proj = None

    logits = np.full((num_heads, num_lines, win + 1), np.float32(-1e9), dtype=np.float32)
    logits[:, :, win] = b_sink[:, None]

    active_offsets = [
        off
        for off in range(-radius, radius + 1)
        if np.any(b_rel[:, off + radius] > np.float32(-1e3))
    ]
    for off in active_offsets:
        q_start = max(0, -off)
        q_end = min(num_lines, num_lines - off)
        if q_start >= q_end:
            continue
        slot = off + radius
        h_act = np.flatnonzero(b_rel[:, slot] > np.float32(-1e3))
        logits[h_act, q_start:q_end, slot] = b_rel[h_act, slot : slot + 1]
        if has_qk and q_proj is not None and k_proj is not None:
            dots = np.sum(
                q_proj[h_act, q_start:q_end, :] * k_proj[h_act, q_start + off : q_end + off, :],
                axis=-1,
                dtype=np.float32,
            )
            logits[h_act, q_start:q_end, slot] = (
                logits[h_act, q_start:q_end, slot] + dots
            ).astype(np.float32)

    weights = _softmax_last(logits)
    merged = np.zeros((num_heads, num_lines, val_dim), dtype=np.float32)
    for off in active_offsets:
        q_start = max(0, -off)
        q_end = min(num_lines, num_lines - off)
        if q_start >= q_end:
            continue
        slot = off + radius
        h_act = np.flatnonzero(b_rel[:, slot] > np.float32(-1e3))
        merged[h_act, q_start:q_end, :] += (
            weights[h_act, q_start:q_end, slot : slot + 1]
            * v_proj[h_act, q_start + off : q_end + off, :]
        ).astype(np.float32)

    attn_out = (
        merged.transpose(1, 0, 2).reshape(num_lines, num_heads * val_dim) @ wo
    ).astype(np.float32)
    if "attn_b" in block:
        attn_out = (attn_out + params[block["attn_b"]]).astype(np.float32)

    if out_dim > 0:
        _write_regs(regs, out_offset, out_dim, attn_out, residual)

    if "ffn1_w" in block and out_dim > 0:
        z_ffn = regs[:, out_offset : out_offset + out_dim]
        fh = _linear_act(
            z_ffn,
            params[block["ffn1_w"]],
            params[block["ffn1_b"]] if "ffn1_b" in block else None,
            block.get("ffn1_act", "relu"),
        )
        if "ffn2_w" in block:
            fo = _linear_act(
                fh,
                params[block["ffn2_w"]],
                params[block["ffn2_b"]] if "ffn2_b" in block else None,
                block.get("ffn2_act", "linear"),
            )
        else:
            fo = fh
        _write_regs(regs, out_offset, out_dim, fo, bool(block.get("ffn_residual", True)))


def _exec_doc_head(
    dh: dict[str, Any],
    params: dict[str, np.ndarray],
    z_ro: np.ndarray,
    lp_mat: np.ndarray | None,
    num_lines: int,
    ro_dim: int,
) -> float:
    d_name = dh["name"]
    pool_mode = dh.get("pool_mode", "mean_max")
    if pool_mode not in _VALID_POOL_MODES:
        raise ValueError(f"Unknown doc_head pool_mode: {pool_mode}")

    if pool_mode == "line_probs_mlp":
        if lp_mat is None:
            raise ValueError(f"doc_head '{d_name}' uses line_probs_mlp without line_w")
        n_h = lp_mat.shape[1]
        if num_lines == 0:
            doc_vec = np.zeros((n_h * 2,), dtype=np.float32)
        else:
            p_max = np.max(lp_mat, axis=0).astype(np.float32)
            p_mean = np.mean(lp_mat, axis=0, dtype=np.float32)
            doc_vec = np.concatenate([p_max, p_mean])
    else:
        prior_lines = np.float32(dh.get("prior_lines", 1.0))
        if num_lines == 0:
            doc_vec = np.zeros((ro_dim * 2,), dtype=np.float32)
        else:
            if "pool_gate_w" in dh:
                gate = _linear_act(
                    z_ro,
                    params[dh["pool_gate_w"]],
                    params[dh["pool_gate_b"]] if "pool_gate_b" in dh else None,
                    "sigmoid",
                )
            else:
                gate = np.ones((num_lines, 1), dtype=np.float32)
            denom = (np.sum(gate, axis=0, dtype=np.float32) + prior_lines).astype(np.float32)
            doc_mean = (np.sum(z_ro * gate, axis=0, dtype=np.float32) / denom).astype(np.float32)
            doc_max = np.max(_apply_act(z_ro, "relu") * gate, axis=0).astype(np.float32)
            doc_vec = np.concatenate([doc_mean, doc_max])

    h_vec = doc_vec
    if "doc1_w" in dh:
        h_vec = _linear_act(
            h_vec,
            params[dh["doc1_w"]],
            params[dh["doc1_b"]] if "doc1_b" in dh else None,
            dh.get("doc1_act", "relu"),
        )
    if "doc2_w" in dh:
        out_v = _linear_act(
            h_vec,
            params[dh["doc2_w"]],
            params[dh["doc2_b"]] if "doc2_b" in dh else None,
            dh.get("doc2_act", "sigmoid"),
        )
    else:
        out_v = _apply_act(h_vec, dh.get("doc2_act", "sigmoid"))
    return float(out_v.ravel()[0])


def _exec_banded_attn_readout(
    block: dict[str, Any],
    mod: dict[str, Any],
    regs: np.ndarray,
    line_probs_out: dict[str, np.ndarray],
    scores_out: dict[str, float],
) -> None:
    params = mod["params"]
    num_lines = regs.shape[0]
    in_offset = int(block.get("in_offset", 0))
    in_dim = int(block.get("in_dim", 0))
    out_offset = int(block.get("out_offset", in_offset))
    out_dim = int(block.get("out_dim", 0))
    residual = bool(block.get("residual", False))

    if "wv" in block and num_lines > 0:
        _exec_banded_attention(
            block, params, regs, in_offset, in_dim, out_offset, out_dim, residual
        )

    has_attn_out = ("wv" in block) and (out_dim > 0)
    ro_off = int(block.get("readout_in_offset", out_offset if has_attn_out else in_offset))
    ro_dim = int(block.get("readout_in_dim", out_dim if has_attn_out else in_dim))
    z_ro = (
        regs[:, ro_off : ro_off + ro_dim]
        if ro_dim > 0
        else np.zeros((num_lines, 0), dtype=np.float32)
    )

    lp_mat: np.ndarray | None = None
    if "line_w" in block:
        head_names = list(block["head_names"])
        n_heads = len(head_names)
        if num_lines == 0:
            lp_mat = np.zeros((0, n_heads), dtype=np.float32)
        else:
            lp_mat = _linear_act(
                z_ro,
                params[block["line_w"]],
                params[block["line_b"]] if "line_b" in block else None,
                block.get("line_act", "sigmoid"),
            )

        doc_pool = block.get("doc_pool", "max")
        if doc_pool not in _VALID_DOC_POOLS:
            raise ValueError(f"Unknown doc_pool: {doc_pool}")
        topk = int(block.get("topk", 3))
        for h_idx, h_name in enumerate(head_names):
            col = lp_mat[:, h_idx].copy()
            line_probs_out[h_name] = col
            if num_lines == 0:
                scores_out[h_name] = 0.0
            elif doc_pool == "mean":
                scores_out[h_name] = float(np.mean(col, dtype=np.float32))
            elif doc_pool == "topk_mean":
                k_eff = min(num_lines, topk)
                scores_out[h_name] = float(np.mean(np.sort(col)[-k_eff:], dtype=np.float32))
            else:
                scores_out[h_name] = float(np.max(col))

    for dh in block.get("doc_heads", ()):
        scores_out[dh["name"]] = _exec_doc_head(
            dh, params, z_ro, lp_mat, num_lines, ro_dim
        )


# ---------------------------------------------------------------------------
# Pure Forward Execution Entrypoints
# ---------------------------------------------------------------------------

def run_grid(mod: dict[str, Any], grid: np.ndarray) -> dict[str, Any]:
    """Execute a loaded .wsp module strictly over a raw (L, C) uint8 byte grid."""
    if grid.ndim != 2 or grid.dtype != np.uint8:
        raise ValueError(
            f"Expected 2D uint8 byte grid, got shape={grid.shape}, dtype={grid.dtype}"
        )

    manifest = mod["manifest"]
    num_lines = int(grid.shape[0])
    num_regs = int(manifest["num_regs"])
    regs = np.zeros((num_lines, num_regs), dtype=np.float32)
    cell_bus: dict[str, np.ndarray] = {}
    line_probs: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}

    dispatch = {
        "byte_conv_prefix": lambda b: _exec_byte_conv_prefix(b, mod, grid, regs, cell_bus),
        "sparse_assoc": lambda b: _exec_sparse_assoc(b, mod, grid, regs, cell_bus),
        "looped_state": lambda b: _exec_looped_state(b, mod, regs),
        "banded_attn_readout": lambda b: _exec_banded_attn_readout(
            b, mod, regs, line_probs, scores
        ),
    }

    for block in manifest["blocks"]:
        fn = dispatch.get(block["type"])
        if fn is None:
            raise ValueError(f"Unsupported block type: {block['type']}")
        fn(block)

    modules_view: dict[str, dict[str, Any]] = {}
    for m_info in manifest.get("modules", ()):
        m_name = m_info["name"]
        heads = m_info.get("heads", ())
        local_heads = m_info.get("local_heads", heads)
        doc_scores = m_info.get("doc_scores", ())
        local_doc_scores = m_info.get("local_doc_scores", doc_scores)

        m_scores: dict[str, float] = {}
        m_lp: dict[str, np.ndarray] = {}
        for g_h, l_h in zip(heads, local_heads, strict=True):
            if g_h in scores:
                m_scores[l_h] = scores[g_h]
            if g_h in line_probs:
                m_lp[l_h] = line_probs[g_h]
        for g_d, l_d in zip(doc_scores, local_doc_scores, strict=True):
            if g_d in scores:
                m_scores[l_d] = scores[g_d]
        modules_view[m_name] = {"scores": m_scores, "line_probs": m_lp}

    return {
        "scores": scores,
        "line_probs": line_probs,
        "modules": modules_view,
        "num_lines": num_lines,
    }


def run(
    mod: dict[str, Any],
    text_or_grid: str | bytes | bytearray | np.ndarray,
) -> dict[str, Any]:
    """Encode text/bytes (if not already a byte grid) and execute the .wsp module."""
    if isinstance(text_or_grid, np.ndarray):
        return run_grid(mod, text_or_grid)
    manifest = mod["manifest"]
    grid = encode_byte_grid(
        text_or_grid,
        cols=int(manifest.get("grid_cols", DEFAULT_GRID_COLS)),
        tab_width=int(manifest.get("tab_width", DEFAULT_TAB_WIDTH)),
    )
    return run_grid(mod, grid)


# ---------------------------------------------------------------------------
# Packing (.wsp Writer), Loading (.wsp Reader), and Inspection
# ---------------------------------------------------------------------------

def _collect_module_heads(blocks: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    heads: list[str] = []
    doc_scores: list[str] = []
    for blk in blocks:
        if blk.get("type") == "banded_attn_readout":
            for h in blk.get("head_names", ()):
                heads.append(str(h))
            for dh in blk.get("doc_heads", ()):
                doc_scores.append(str(dh["name"]))
    return heads, doc_scores


def _validate_sparse_block(blk: dict[str, Any]) -> None:
    mode = blk.get("mode")
    if mode not in ("token_hash", "byte_ngram", "key_hash", "feature_assoc"):
        raise ValueError(f"Unknown sparse_assoc mode: {mode}")
    if mode in ("token_hash", "byte_ngram"):
        reduce_mode = blk.get("reduce", "sum")
        if reduce_mode not in _VALID_REDUCES:
            raise ValueError(f"Unknown sparse_assoc reduce mode: {reduce_mode}")
        simhash_dim = int(blk.get("simhash_dim", 0))
        if simhash_dim < 0 or simhash_dim > MAX_SIMHASH_DIM:
            raise ValueError(f"simhash_dim must be in 0..{MAX_SIMHASH_DIM}, got {simhash_dim}")
    elif mode == "key_hash":
        num_buckets = int(blk.get("num_buckets", 65536))
        if num_buckets < 1 or num_buckets > MAX_KEY_BUCKETS:
            raise ValueError(f"num_buckets must be in 1..{MAX_KEY_BUCKETS}, got {num_buckets}")
        select = blk.get("select", "first")
        if select not in _VALID_SELECTS:
            raise ValueError(f"Unknown key_hash select mode: {select}")


def _validate_looped_block(blk: dict[str, Any]) -> None:
    direction = blk.get("direction", "forward")
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(f"Unknown looped_state direction: {direction}")
    num_passes = int(blk.get("num_passes", 1))
    if num_passes < 1 or num_passes > MAX_LOOP_PASSES:
        raise ValueError(f"num_passes must be in 1..{MAX_LOOP_PASSES}, got {num_passes}")
    slots = blk.get("slots")
    if slots and int(slots.get("num_slots", 0)) > 0:
        rr = slots.get("read_reduce", "max")
        if rr not in _VALID_READ_REDUCES:
            raise ValueError(f"Unknown slot read_reduce: {rr}")
        sm = slots.get("slot_mode", "accumulate")
        if sm not in _VALID_SLOT_MODES:
            raise ValueError(f"Unknown slot_mode: {sm}")


def _validate_readout_block(blk: dict[str, Any]) -> None:
    doc_pool = blk.get("doc_pool", "max")
    if doc_pool not in _VALID_DOC_POOLS:
        raise ValueError(f"Unknown doc_pool: {doc_pool}")
    for dh in blk.get("doc_heads", ()):
        pm = dh.get("pool_mode", "mean_max")
        if pm not in _VALID_POOL_MODES:
            raise ValueError(f"Unknown doc_head pool_mode: {pm}")


def _normalize_block(blk: dict[str, Any], grid_cols: int) -> None:
    btype = blk.get("type")
    if btype not in _VALID_BLOCK_TYPES:
        raise ValueError(f"Invalid block type: {btype}")
    if btype in ("byte_conv_prefix", "sparse_assoc") and "grid_cols" not in blk:
        blk["grid_cols"] = grid_cols

    needs_in = (
        btype in ("looped_state", "banded_attn_readout")
        or (btype == "sparse_assoc" and blk.get("mode") == "feature_assoc")
    )
    if needs_in:
        blk["in_offset"] = int(blk.get("in_offset", 0))

    if btype == "banded_attn_readout":
        _validate_readout_block(blk)
        if "out_offset" in blk or "wv" in blk:
            blk["out_offset"] = int(blk.get("out_offset", blk["in_offset"]))
        return

    blk["out_offset"] = int(blk.get("out_offset", 0))
    if btype == "byte_conv_prefix":
        blk["out_dim"] = int(blk.get("out_dim", 0))
        for bank in blk.get("conv_banks", ()):
            pool_kind = bank.get("pool", "sum")
            if pool_kind not in _VALID_BANK_POOLS:
                raise ValueError(f"Unknown conv_bank pool: {pool_kind}")
    elif btype == "sparse_assoc":
        _validate_sparse_block(blk)
    elif btype == "looped_state":
        _validate_looped_block(blk)


def _normalize_blocks(blocks: list[dict[str, Any]], grid_cols: int) -> None:
    for blk in blocks:
        _normalize_block(blk, grid_cols)


def save(
    manifest: dict[str, Any],
    tensors: dict[str, Any],
    out_path: str | Path,
) -> dict[str, Any]:
    """Validate and pack a manifest and tensors into a compressed .wsp file."""
    m_copy = copy.deepcopy(manifest)
    m_copy["abi_version"] = ABI_VERSION
    grid_cols = int(m_copy.get("grid_cols", DEFAULT_GRID_COLS))
    tab_width = int(m_copy.get("tab_width", DEFAULT_TAB_WIDTH))
    num_regs = int(m_copy["num_regs"])
    if grid_cols < 1:
        raise ValueError(f"grid_cols must be >= 1, got {grid_cols}")
    if tab_width < 0:
        raise ValueError(f"tab_width must be >= 0, got {tab_width}")
    if num_regs < 0:
        raise ValueError(f"num_regs must be >= 0, got {num_regs}")

    m_copy["grid_cols"] = grid_cols
    m_copy["tab_width"] = tab_width
    m_copy["num_regs"] = num_regs

    blocks = m_copy.get("blocks", [])
    _normalize_blocks(blocks, grid_cols)

    if "modules" not in m_copy:
        mod_name = str(m_copy.pop("module_name", "main"))
        heads, doc_scores = _collect_module_heads(blocks)
        m_copy["modules"] = [{
            "name": mod_name,
            "reg_offset": 0,
            "reg_dim": num_regs,
            "heads": heads,
            "local_heads": list(heads),
            "doc_scores": doc_scores,
            "local_doc_scores": list(doc_scores),
        }]
        for blk in blocks:
            blk.setdefault("module", mod_name)
    else:
        m_copy.pop("module_name", None)

    trit_dict = dict(tensors.get("trits", {}))
    vec_dict = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in tensors.get("vecs", {}).items()
    }
    lut_dict = {
        k: np.asarray(v, dtype=np.uint8)
        for k, v in tensors.get("luts", {}).items()
    }
    sp_dict = dict(tensors.get("sparse_tables", {}))
    explicit_scales = dict(tensors.get("scales", {}))

    overlap = set(trit_dict.keys()) & set(vec_dict.keys())
    if overlap:
        dup = sorted(overlap)[0]
        raise ValueError(f"Tensor name collision between trits and vecs: '{dup}'")

    trit_entries: list[dict[str, Any]] = []
    trit_chunks: list[np.ndarray] = []
    trit_byte_offset = 0
    total_trits = 0
    nonzero_trits = 0

    for name, item in trit_dict.items():
        scale_ref: str | None = explicit_scales.get(name)
        if isinstance(item, tuple):
            mat, sc = item
            if isinstance(sc, str):
                scale_ref = sc
            elif sc is not None:
                scale_ref = f"{name}__scale"
                if scale_ref in vec_dict or scale_ref in trit_dict:
                    raise ValueError(
                        f"Auto-generated scale name '{scale_ref}' collides with an existing tensor"
                    )
                vec_dict[scale_ref] = np.asarray(sc, dtype=np.float32).ravel()
        else:
            mat = item

        arr = np.asarray(mat)
        packed = pack_trits(arr)
        trit_chunks.append(packed)
        entry: dict[str, Any] = {
            "name": name,
            "shape": [int(d) for d in arr.shape],
            "byte_offset": trit_byte_offset,
            "packed_bytes": int(len(packed)),
        }
        if scale_ref is not None:
            entry["scale"] = scale_ref
        trit_entries.append(entry)
        trit_byte_offset += int(len(packed))
        total_trits += int(arr.size)
        nonzero_trits += int(np.count_nonzero(arr))

    sp_entries: list[dict[str, Any]] = []
    sp_key_chunks: list[np.ndarray] = []
    sp_indptr_chunks: list[np.ndarray] = []
    sp_col_chunks: list[np.ndarray] = []
    sp_val_chunks: list[np.ndarray] = []
    k_off = ip_off = c_off = v_off = 0

    for name, tbl in sp_dict.items():
        keys = np.asarray(tbl["keys"], dtype=np.uint32).ravel()
        indptr = np.asarray(tbl["indptr"], dtype=np.int32).ravel()
        cols = np.asarray(tbl["cols"], dtype=np.uint16).ravel()
        vals = np.asarray(tbl["vals"], dtype=np.int8).ravel()
        out_dim = int(tbl["out_dim"])

        if len(keys) > 1 and not np.all(keys[:-1] < keys[1:]):
            raise ValueError(f"Sparse table '{name}' keys must be strictly ascending uint32")
        if len(indptr) != len(keys) + 1:
            raise ValueError(f"Sparse table '{name}' indptr length mismatch")
        if len(cols) != len(vals) or (len(indptr) > 0 and int(indptr[-1]) != len(cols)):
            raise ValueError(f"Sparse table '{name}' CSR nnz mismatch")

        scale_ref = None
        if "scale" in tbl and tbl["scale"] is not None:
            sc = tbl["scale"]
            if isinstance(sc, str):
                scale_ref = sc
            else:
                scale_ref = f"{name}__scale"
                if scale_ref in vec_dict or scale_ref in trit_dict:
                    raise ValueError(
                        f"Auto-generated scale name '{scale_ref}' collides with an existing tensor"
                    )
                vec_dict[scale_ref] = np.asarray(sc, dtype=np.float32).ravel()

        sp_key_chunks.append(keys)
        sp_indptr_chunks.append(indptr)
        sp_col_chunks.append(cols)
        sp_val_chunks.append(vals)

        sp_entry: dict[str, Any] = {
            "name": name,
            "num_keys": int(len(keys)),
            "nnz": int(len(cols)),
            "out_dim": out_dim,
            "keys_offset": k_off,
            "indptr_offset": ip_off,
            "indptr_len": int(len(indptr)),
            "cols_offset": c_off,
            "vals_offset": v_off,
        }
        if scale_ref is not None:
            sp_entry["scale"] = scale_ref
        sp_entries.append(sp_entry)

        k_off += int(len(keys))
        ip_off += int(len(indptr))
        c_off += int(len(cols))
        v_off += int(len(vals))

    vec_entries: list[dict[str, Any]] = []
    vec_chunks: list[np.ndarray] = []
    vec_off = 0
    for name, arr in vec_dict.items():
        flat = arr.astype(np.float32).ravel()
        vec_chunks.append(flat)
        vec_entries.append({
            "name": name,
            "shape": [int(d) for d in arr.shape],
            "offset": vec_off,
            "length": int(len(flat)),
        })
        vec_off += int(len(flat))

    lut_entries: list[dict[str, Any]] = []
    lut_chunks: list[np.ndarray] = []
    lut_off = 0
    for name, arr in lut_dict.items():
        flat = arr.astype(np.uint8).ravel()
        if len(flat) != 256:
            raise ValueError(f"LUT '{name}' must have length 256, got {len(flat)}")
        lut_chunks.append(flat)
        lut_entries.append({
            "name": name,
            "shape": [256],
            "offset": lut_off,
            "length": 256,
        })
        lut_off += 256

    m_copy["tensors"] = {
        "trits": trit_entries,
        "vecs": vec_entries,
        "luts": lut_entries,
        "sparse_tables": sp_entries,
    }

    manifest_bytes = np.frombuffer(
        json.dumps(m_copy, separators=(",", ":"), sort_keys=False).encode("utf-8"),
        dtype=np.uint8,
    )
    trits_buf = np.concatenate(trit_chunks) if trit_chunks else np.zeros((0,), dtype=np.uint8)
    vecs_buf = np.concatenate(vec_chunks) if vec_chunks else np.zeros((0,), dtype=np.float32)
    luts_buf = np.concatenate(lut_chunks) if lut_chunks else np.zeros((0,), dtype=np.uint8)
    sp_keys_buf = np.concatenate(sp_key_chunks) if sp_key_chunks else np.zeros((0,), dtype=np.uint32)
    sp_indptr_buf = (
        np.concatenate(sp_indptr_chunks) if sp_indptr_chunks else np.zeros((0,), dtype=np.int32)
    )
    sp_cols_buf = np.concatenate(sp_col_chunks) if sp_col_chunks else np.zeros((0,), dtype=np.uint16)
    sp_vals_buf = np.concatenate(sp_val_chunks) if sp_val_chunks else np.zeros((0,), dtype=np.int8)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as fh:
        np.savez_compressed(
            fh,
            manifest=manifest_bytes,
            trits=trits_buf,
            vecs=vecs_buf,
            luts=luts_buf,
            sp_keys=sp_keys_buf,
            sp_indptr=sp_indptr_buf,
            sp_cols=sp_cols_buf,
            sp_vals=sp_vals_buf,
        )

    size_bytes = out_file.stat().st_size
    return {
        "path": str(out_file),
        "size_bytes": size_bytes,
        "size_kib": round(size_bytes / 1024.0, 3),
        "total_trits": total_trits,
        "nonzero_trits": nonzero_trits,
        "num_vecs": int(len(vecs_buf)),
        "num_sparse_keys": int(len(sp_keys_buf)),
        "num_sparse_nnz": int(len(sp_cols_buf)),
        "num_blocks": len(blocks),
    }


def _read_raw_wsp(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray], int]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Model file not found: {target}")
    size_bytes = target.stat().st_size
    if not zipfile.is_zipfile(target):
        raise ValueError(f"Invalid .wsp archive: {target}")

    try:
        with np.load(target, allow_pickle=False) as arc:
            missing = [k for k in _REQUIRED_ARCHIVE_KEYS if k not in arc.files]
            if missing:
                raise ValueError(
                    f"Invalid .wsp archive '{target}': missing {', '.join(missing)}"
                )
            manifest_bytes = bytes(arc["manifest"].astype(np.uint8).tobytes())
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if manifest.get("abi_version") != ABI_VERSION:
                raise ValueError(f"Unsupported ABI version: {manifest.get('abi_version')}")
            raw = {
                "trits": arc["trits"].astype(np.uint8, copy=True),
                "vecs": arc["vecs"].astype(np.float32, copy=True),
                "luts": arc["luts"].astype(np.uint8, copy=True),
                "sp_keys": arc["sp_keys"].astype(np.uint32, copy=True),
                "sp_indptr": arc["sp_indptr"].astype(np.int32, copy=True),
                "sp_cols": arc["sp_cols"].astype(np.uint16, copy=True),
                "sp_vals": arc["sp_vals"].astype(np.int8, copy=True),
            }
    except ValueError:
        raise
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError, OSError) as exc:
        raise ValueError(f"Invalid .wsp archive: {target} ({exc})") from exc
    return manifest, raw, size_bytes


def load(path: str | Path) -> dict[str, Any]:
    """Load and unpack a .wsp binary file into a runnable module dict."""
    manifest, raw, size_bytes = _read_raw_wsp(path)
    t_meta = manifest["tensors"]

    params: dict[str, np.ndarray] = {}
    for ve in t_meta.get("vecs", ()):
        off = int(ve["offset"])
        ln = int(ve["length"])
        shape = tuple(int(d) for d in ve["shape"])
        params[ve["name"]] = (
            raw["vecs"][off : off + ln].reshape(shape).astype(np.float32, copy=True)
        )

    total_trits = 0
    nonzero_trits = 0
    for te in t_meta.get("trits", ()):
        bo = int(te["byte_offset"])
        pb = int(te["packed_bytes"])
        shape = tuple(int(d) for d in te["shape"])
        mat = unpack_trits(raw["trits"][bo : bo + pb], shape)
        total_trits += int(mat.size)
        nonzero_trits += int(np.count_nonzero(mat))
        scale_name = te.get("scale")
        if scale_name is not None:
            mat = (mat * params[scale_name]).astype(np.float32)
        params[te["name"]] = mat

    luts: dict[str, np.ndarray] = {}
    for le in t_meta.get("luts", ()):
        off = int(le["offset"])
        luts[le["name"]] = raw["luts"][off : off + 256].copy()

    sparse_tables: dict[str, dict[str, Any]] = {}
    for se in t_meta.get("sparse_tables", ()):
        ko = int(se["keys_offset"])
        nk = int(se["num_keys"])
        io = int(se["indptr_offset"])
        il = int(se["indptr_len"])
        co = int(se["cols_offset"])
        vo = int(se["vals_offset"])
        nnz = int(se["nnz"])
        sc_name = se.get("scale")
        scale = params[sc_name].ravel() if sc_name is not None else np.ones((1,), dtype=np.float32)
        sparse_tables[se["name"]] = {
            "keys": raw["sp_keys"][ko : ko + nk].copy(),
            "indptr": raw["sp_indptr"][io : io + il].copy(),
            "cols": raw["sp_cols"][co : co + nnz].copy(),
            "vals": raw["sp_vals"][vo : vo + nnz].copy(),
            "out_dim": int(se["out_dim"]),
            "scale": scale.astype(np.float32),
        }

    return {
        "manifest": manifest,
        "params": params,
        "luts": luts,
        "sparse_tables": sparse_tables,
        "stats": {
            "size_bytes": size_bytes,
            "size_kib": round(size_bytes / 1024.0, 3),
            "total_trits": total_trits,
            "nonzero_trits": nonzero_trits,
            "num_vecs": int(len(raw["vecs"])),
            "num_sparse_keys": int(len(raw["sp_keys"])),
            "num_sparse_nnz": int(len(raw["sp_cols"])),
            "num_blocks": len(manifest["blocks"]),
        },
    }


def inspect(path_or_mod: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Return a clean summary of a .wsp file or already-loaded module dict."""
    if isinstance(path_or_mod, dict):
        mod = path_or_mod
        src_path = None
    else:
        src_path = str(path_or_mod)
        mod = load(path_or_mod)

    manifest = mod["manifest"]
    stats = mod["stats"]
    t_meta = manifest["tensors"]

    return {
        "path": src_path,
        "abi_version": manifest["abi_version"],
        "size_bytes": stats["size_bytes"],
        "size_kib": stats["size_kib"],
        "grid_cols": int(manifest["grid_cols"]),
        "tab_width": int(manifest["tab_width"]),
        "num_regs": int(manifest["num_regs"]),
        "num_blocks": len(manifest["blocks"]),
        "total_trits": stats["total_trits"],
        "nonzero_trits": stats["nonzero_trits"],
        "num_vecs": stats["num_vecs"],
        "num_luts": len(t_meta.get("luts", ())),
        "num_sparse_tables": len(t_meta.get("sparse_tables", ())),
        "num_sparse_keys": stats["num_sparse_keys"],
        "num_sparse_nnz": stats["num_sparse_nnz"],
        "modules": [
            {
                "name": m["name"],
                "reg_offset": int(m["reg_offset"]),
                "reg_dim": int(m["reg_dim"]),
                "heads": list(m.get("heads", ())),
                "doc_scores": list(m.get("doc_scores", ())),
            }
            for m in manifest.get("modules", ())
        ],
        "blocks": [
            {
                "id": blk.get("id", f"block_{idx}"),
                "type": blk["type"],
                "mode": blk.get("mode"),
                "module": blk.get("module"),
                "in_offset": blk.get("in_offset"),
                "in_dim": blk.get("in_dim"),
                "out_offset": blk.get("out_offset"),
                "out_dim": blk.get("out_dim"),
            }
            for idx, blk in enumerate(manifest.get("blocks", ()))
        ],
    }

# ---------------------------------------------------------------------------
# Neural Linker (Merge Multiple .wsp Binaries with Zero Interference)
# ---------------------------------------------------------------------------

_BLOCK_TENSOR_FIELDS = (
    "tok_emb", "col_emb", "pre_conv_w", "pre_conv_b", "pref1_w", "gate1_w", "gate1_b",
    "pref2_w", "fuse_w", "fuse_b", "col_sum_w", "col_sum_b", "col_max_w", "col_max_b",
    "mlp1_w", "mlp1_b", "mlp2_w", "mlp2_b",
    "lut", "table", "out_b", "key_w", "key_b", "val_w", "val_b", "gate_w", "gate_b",
    "init_state", "h_w", "h_b", "keep_w", "keep_b", "upd_w", "upd_b", "out_w",
    "wq", "wk", "wv", "wo", "b_rel", "b_sink", "attn_b",
    "ffn1_w", "ffn1_b", "ffn2_w", "ffn2_b", "line_w", "line_b",
)
_SLOT_TENSOR_FIELDS = (
    "slot_keep_w", "slot_keep_b", "slot_val_w", "slot_val_b", "slot_gate_w", "slot_gate_b",
)
_DOC_HEAD_TENSOR_FIELDS = (
    "pool_gate_w", "pool_gate_b", "doc1_w", "doc1_b", "doc2_w", "doc2_b",
)
_BUS_FIELDS = ("cell_out", "mask_bus")
_OFFSET_FIELDS = ("in_offset", "out_offset", "readout_in_offset", "compare_in_offset")


def _unique_name(base: str, used: set[str]) -> str:
    cand = base
    suffix = 1
    while cand in used:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _relocate_block(
    block: dict[str, Any],
    pfx: str,
    reg_shift: int,
    head_rename_map: dict[str, str],
    fallback_head_prefix: str,
    module_name_map: dict[str, str],
) -> dict[str, Any]:
    blk = copy.deepcopy(block)
    if "id" in blk:
        blk["id"] = f"{pfx}{blk['id']}"
    if "module" in blk and blk["module"] in module_name_map:
        blk["module"] = module_name_map[blk["module"]]

    for field in _BLOCK_TENSOR_FIELDS:
        if field in blk and blk[field] is not None:
            blk[field] = f"{pfx}{blk[field]}"
    for field in _BUS_FIELDS:
        if field in blk and blk[field] is not None:
            blk[field] = f"{pfx}{blk[field]}"
    for field in _OFFSET_FIELDS:
        if field in blk and blk[field] is not None:
            blk[field] = int(blk[field]) + reg_shift

    for bank in blk.get("conv_banks", ()):
        if "w" in bank:
            bank["w"] = f"{pfx}{bank['w']}"
        if "b" in bank and bank["b"] is not None:
            bank["b"] = f"{pfx}{bank['b']}"

    slots = blk.get("slots")
    if isinstance(slots, dict):
        for field in _SLOT_TENSOR_FIELDS:
            if field in slots and slots[field] is not None:
                slots[field] = f"{pfx}{slots[field]}"

    if "head_names" in blk:
        blk["head_names"] = [
            head_rename_map.get(h, f"{fallback_head_prefix}{h}")
            for h in blk["head_names"]
        ]

    for dh in blk.get("doc_heads", ()):
        old_name = dh["name"]
        dh["name"] = head_rename_map.get(old_name, f"{fallback_head_prefix}{old_name}")
        for field in _DOC_HEAD_TENSOR_FIELDS:
            if field in dh and dh[field] is not None:
                dh[field] = f"{pfx}{dh[field]}"

    return blk


def _verify_unique_outputs(linked_blocks: list[dict[str, Any]]) -> None:
    seen_out_names: set[str] = set()
    for blk in linked_blocks:
        if blk.get("type") != "banded_attn_readout":
            continue
        for hn in blk.get("head_names", ()):
            if hn in seen_out_names:
                raise ValueError(f"Linker head collision detected: '{hn}'")
            seen_out_names.add(hn)
        for dh in blk.get("doc_heads", ()):
            dn = dh["name"]
            if dn in seen_out_names:
                raise ValueError(f"Linker doc_head collision detected: '{dn}'")
            seen_out_names.add(dn)


def link(
    wsp_paths: list[str | Path],
    out_path: str | Path,
    module_names: list[str] | None = None,
) -> dict[str, Any]:
    """Link 2 or more .wsp files into one flat .wsp binary with zero interference."""
    if len(wsp_paths) < 2:
        raise ValueError("link requires at least 2 input .wsp files")
    if module_names is not None and len(module_names) != len(wsp_paths):
        raise ValueError("module_names length must match wsp_paths length")

    loaded = [_read_raw_wsp(p) for p in wsp_paths]
    tab_widths = {int(m.get("tab_width", DEFAULT_TAB_WIDTH)) for m, _, _ in loaded}
    if len(tab_widths) != 1:
        raise ValueError(f"Cannot link modules with mismatched tab_width: {sorted(tab_widths)}")
    tab_width = next(iter(tab_widths))
    linked_grid_cols = max(int(m.get("grid_cols", DEFAULT_GRID_COLS)) for m, _, _ in loaded)

    used_mod_names: set[str] = set()
    used_prefixes: set[str] = set()

    linked_modules_meta: list[dict[str, Any]] = []
    linked_blocks: list[dict[str, Any]] = []
    linked_trits_meta: list[dict[str, Any]] = []
    linked_vecs_meta: list[dict[str, Any]] = []
    linked_luts_meta: list[dict[str, Any]] = []
    linked_sp_meta: list[dict[str, Any]] = []

    chunks: dict[str, list[np.ndarray]] = {
        "trits": [],
        "vecs": [],
        "luts": [],
        "sp_keys": [],
        "sp_indptr": [],
        "sp_cols": [],
        "sp_vals": [],
    }
    offsets = {k: 0 for k in chunks}
    sp_offset_fields = (
        ("keys_offset", "sp_keys"),
        ("indptr_offset", "sp_indptr"),
        ("cols_offset", "sp_cols"),
        ("vals_offset", "sp_vals"),
    )
    reg_cursor = 0

    for idx, (manifest, raw, _) in enumerate(loaded):
        in_mods = manifest.get("modules", [])
        override = module_names[idx] if module_names is not None else None

        if len(in_mods) == 1:
            base_name = override or str(in_mods[0]["name"])
            unique_name = _unique_name(base_name, used_mod_names)
            mod_name_map = {str(in_mods[0]["name"]): unique_name}
            fallback_head_prefix = f"{unique_name}."
            pfx_base = unique_name
        else:
            mod_name_map = {}
            for mi in in_mods:
                old_n = str(mi["name"])
                cand_base = f"{override}_{old_n}" if override else old_n
                mod_name_map[old_n] = _unique_name(cand_base, used_mod_names)
            fallback_head_prefix = f"{override}." if override else ""
            pfx_base = override or f"bundle{idx}"

        pfx = f"{_unique_name(pfx_base, used_prefixes)}__"

        reg_shift = reg_cursor
        reg_cursor += int(manifest["num_regs"])

        head_rename_map: dict[str, str] = {}
        for mi in in_mods:
            new_m_name = mod_name_map[str(mi["name"])]
            old_heads = list(mi.get("heads", ()))
            local_heads = list(mi.get("local_heads", old_heads))
            old_docs = list(mi.get("doc_scores", ()))
            local_docs = list(mi.get("local_doc_scores", old_docs))

            new_heads: list[str] = []
            for old_h, loc_h in zip(old_heads, local_heads, strict=True):
                nh = f"{new_m_name}.{loc_h}"
                head_rename_map[old_h] = nh
                new_heads.append(nh)

            new_docs: list[str] = []
            for old_d, loc_d in zip(old_docs, local_docs, strict=True):
                nd = f"{new_m_name}.{loc_d}"
                head_rename_map[old_d] = nd
                new_docs.append(nd)

            linked_modules_meta.append({
                "name": new_m_name,
                "reg_offset": int(mi["reg_offset"]) + reg_shift,
                "reg_dim": int(mi["reg_dim"]),
                "heads": new_heads,
                "local_heads": local_heads,
                "doc_scores": new_docs,
                "local_doc_scores": local_docs,
            })

        t_meta = manifest["tensors"]
        for te in t_meta.get("trits", ()):
            e = copy.deepcopy(te)
            e["name"] = f"{pfx}{e['name']}"
            e["byte_offset"] = int(e["byte_offset"]) + offsets["trits"]
            if "scale" in e and e["scale"] is not None:
                e["scale"] = f"{pfx}{e['scale']}"
            linked_trits_meta.append(e)

        for ve in t_meta.get("vecs", ()):
            e = copy.deepcopy(ve)
            e["name"] = f"{pfx}{e['name']}"
            e["offset"] = int(e["offset"]) + offsets["vecs"]
            linked_vecs_meta.append(e)

        for le in t_meta.get("luts", ()):
            e = copy.deepcopy(le)
            e["name"] = f"{pfx}{e['name']}"
            e["offset"] = int(e["offset"]) + offsets["luts"]
            linked_luts_meta.append(e)

        for se in t_meta.get("sparse_tables", ()):
            e = copy.deepcopy(se)
            e["name"] = f"{pfx}{e['name']}"
            for field, buf_key in sp_offset_fields:
                e[field] = int(e[field]) + offsets[buf_key]
            if "scale" in e and e["scale"] is not None:
                e["scale"] = f"{pfx}{e['scale']}"
            linked_sp_meta.append(e)

        for key in chunks:
            chunks[key].append(raw[key])
            offsets[key] += int(len(raw[key]))

        orig_cols = int(manifest.get("grid_cols", DEFAULT_GRID_COLS))
        norm_blocks = copy.deepcopy(manifest["blocks"])
        _normalize_blocks(norm_blocks, orig_cols)
        for blk in norm_blocks:
            rel_blk = _relocate_block(
                blk, pfx, reg_shift, head_rename_map, fallback_head_prefix, mod_name_map
            )
            linked_blocks.append(rel_blk)

    _verify_unique_outputs(linked_blocks)

    linked_manifest = {
        "abi_version": ABI_VERSION,
        "grid_cols": linked_grid_cols,
        "tab_width": tab_width,
        "num_regs": reg_cursor,
        "modules": linked_modules_meta,
        "tensors": {
            "trits": linked_trits_meta,
            "vecs": linked_vecs_meta,
            "luts": linked_luts_meta,
            "sparse_tables": linked_sp_meta,
        },
        "blocks": linked_blocks,
    }

    manifest_bytes = np.frombuffer(
        json.dumps(linked_manifest, separators=(",", ":"), sort_keys=False).encode("utf-8"),
        dtype=np.uint8,
    )
    dtypes = {
        "trits": np.uint8,
        "vecs": np.float32,
        "luts": np.uint8,
        "sp_keys": np.uint32,
        "sp_indptr": np.int32,
        "sp_cols": np.uint16,
        "sp_vals": np.int8,
    }
    merged_arrays = {
        k: (np.concatenate(chunks[k]) if chunks[k] else np.zeros((0,), dtype=dt))
        for k, dt in dtypes.items()
    }
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as fh:
        np.savez_compressed(fh, manifest=manifest_bytes, **merged_arrays)

    size_bytes = out_file.stat().st_size
    return {
        "path": str(out_file),
        "size_bytes": size_bytes,
        "size_kib": round(size_bytes / 1024.0, 3),
        "num_modules": len(linked_modules_meta),
        "modules": [m["name"] for m in linked_modules_meta],
        "num_regs": reg_cursor,
        "num_blocks": len(linked_blocks),
    }

__all__ = [
    "ABI_VERSION",
    "DEFAULT_GRID_COLS",
    "DEFAULT_TAB_WIDTH",
    "build_sparse_table",
    "encode_byte_grid",
    "fnv1a_bytes",
    "hash_combine",
    "hash_ngram",
    "hash_skip_bigram",
    "hash_skip_bigram_ids",
    "hash_token",
    "inspect",
    "link",
    "load",
    "make_lut",
    "pack_trits",
    "run",
    "run_grid",
    "save",
    "unpack_trits",
]
