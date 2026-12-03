"""codehygiene v0.8.0 — Zero-SGD Weight-Space Compiler for `codehygiene/behavioral.wsp`.

Compiles a portable <= 16 KiB `microwsp` ABI v1.0 micro-binary detecting three
deep, multi-hop, stateful behavioral code-friction pathologies across polyglot
source files (Python, JS/TS, Go, Rust, C/C++, Java, Ruby, Swift, Perl, Fortran,
MATLAB, Kotlin):

  1. `mutable_scope_entanglement`
     Keyed-slot `looped_state` memory (256 hash buckets x 3 channels) tracking
     distinct scalar LHS variable hashes mutated across conditional branches
     inside loops within one enclosing function scope (excluding container
     subscript/dict writes `arr[idx] = ...` and resetting cleanly at function
     and class/type boundaries).

  2. `non_monotonic_loop_and_cursor_mutation`
     Multi-hop `sparse_assoc(key_hash)` + `looped_state(slots)` linking active
     enclosing loop header variables (`for`/`while`/`until`/`do`) and subscript
     cursors (`arr[idx]`) to conditional-branch decrements, non-unit jumps,
     `for`-body counter steps, double-bracket stack mutations, or multi-site
     branch cursor updates, while allowing clean single-step `+1` scanner guards
     and top-level-only RHS arithmetic checks.

  3. `phase_interleaved_monolith`
     `sparse_assoc(token_hash)` capability hashing across 4 orthogonal phases
     (I/O, parse/wire including `struct`/`unpack`, compute/math, state/pack)
     plus abrupt process exits (`exit`, `stop`, `die`, `abort`, `panic`), fed
     into a function-scoped `looped_state` phase-transition accumulator with a
     binary `S_HASPREV` latch and pigeonhole-exact interleaving (`>= 4` phase
     switches across 4 phases).

Zero training, zero SGD, and zero runtime regex/AST/string matching — purely
compiled ternary tensors (`{-1, 0, +1}` packed at 5 trits/byte), float32
biases/scales, 256-byte LUTs, and sorted uint32 CSR sparse tables executed
identically by `codehygiene/wsp.py` and `codehygiene/wsp.mjs`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import wsp
except ImportError:
    _PKG_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PKG_ROOT not in sys.path:
        sys.path.insert(0, _PKG_ROOT)
    from codehygiene import wsp

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_PATH = THIS_DIR / "behavioral.wsp"

GRID_COLS = 128
TAB_WIDTH = 2
NUM_REGS = 110
ENT_SLOTS = 256
CUR_SLOTS = 512
KEY_BUCKETS = 65536
MAX_BINARY_BYTES = 16 * 1024

# Exact IEEE-754 powers of 2 prevent float32 ULP drift across Python and JS.
INDENT_SCALE = 1.0 / 256.0
HALF_SPACE = 0.5 / 256.0
IND_GATE_SCALE = 1024.0
LINE_SCALE = 1.0 / 32.0

HEAD_NAMES = [
    "mutable_scope_entanglement",
    "non_monotonic_loop_and_cursor_mutation",
    "phase_interleaved_monolith",
]

__all__ = [
    "DEFAULT_OUT_PATH",
    "HEAD_NAMES",
    "compile_behavioral",
    "main",
]


# ---------------------------------------------------------------------------
# Block 0: byte_conv_prefix (Masking, Syntax Geometry & Cell Masks)
# ---------------------------------------------------------------------------

def _build_b0_tok_and_preconv(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> tuple[int, int, dict[str, int]]:
    e_names = (
        "E_ACT", "E_NS", "E_SP", "E_ALPHA", "E_DIG", "E_ID",
        "E_DQ", "E_SQ", "E_BQ", "E_BSL",
        "E_EQ", "E_COL", "E_SEMI", "E_COM", "E_DOT",
        "E_PLUS", "E_MIN", "E_STAR", "E_SL", "E_PCT",
        "E_BANG", "E_AMP", "E_PIPE", "E_CAR", "E_LT", "E_GT", "E_HASH",
        "E_LP", "E_RP", "E_LBK", "E_RBK", "E_LBR", "E_RBR", "E_ONE",
    )
    idx = {name: i for i, name in enumerate(e_names)}
    d_e = len(e_names)

    tok = np.zeros((128, d_e), dtype=np.int8)
    tok[1:, idx["E_ACT"]] = 1
    tok[33:, idx["E_NS"]] = 1
    tok[32, idx["E_SP"]] = 1
    for c in range(ord("a"), ord("z") + 1):
        tok[c, idx["E_ALPHA"]] = 1
        tok[c, idx["E_ID"]] = 1
    for c in range(ord("A"), ord("Z") + 1):
        tok[c, idx["E_ALPHA"]] = 1
        tok[c, idx["E_ID"]] = 1
    for c in range(ord("0"), ord("9") + 1):
        tok[c, idx["E_DIG"]] = 1
        tok[c, idx["E_ID"]] = 1
    tok[ord("_"), idx["E_ID"]] = 1
    tok[ord("$"), idx["E_ID"]] = 1
    tok[ord("1"), idx["E_ONE"]] = 1

    ch_map = [
        ('"', "E_DQ"), ("'", "E_SQ"), ("`", "E_BQ"), ("\\", "E_BSL"),
        ("=", "E_EQ"), (":", "E_COL"), (";", "E_SEMI"), (",", "E_COM"), (".", "E_DOT"),
        ("+", "E_PLUS"), ("-", "E_MIN"), ("*", "E_STAR"), ("/", "E_SL"), ("%", "E_PCT"),
        ("!", "E_BANG"), ("&", "E_AMP"), ("|", "E_PIPE"), ("^", "E_CAR"),
        ("<", "E_LT"), (">", "E_GT"), ("#", "E_HASH"),
        ("(", "E_LP"), (")", "E_RP"), ("[", "E_LBK"), ("]", "E_RBK"), ("{", "E_LBR"), ("}", "E_RBR"),
    ]
    for sym, key in ch_map:
        tok[ord(sym), idx[key]] = 1
    trits["b0.tok_emb"] = tok

    p_names = (
        "P_ESC_DQ", "P_CHAR_DQ", "P_ESC_SQ", "P_CHAR_SQ", "P_ESC_BQ",
        "P_TDQ", "P_TSQ",
        "P_SLASH2", "P_BLK_OPEN", "P_BLK_CLOSE", "P_HASH_COMM", "P_BANG_LEAD",
        "P_EQ_BAD", "P_ADD_EQ", "P_SUB_EQ", "P_OTHER_COMP",
        "P_INC", "P_DEC", "P_DBL_BRK",
        "P_ARITH", "P_COLON_SINGLE", "P_SHIFT_OP", "P_APOS_SQ",
    )
    for i, name in enumerate(p_names):
        idx[name] = i
    d_pre = len(p_names)

    pre_w = np.zeros((5, d_e, d_pre), dtype=np.int8)
    pre_b = np.zeros((d_pre,), dtype=np.float32)

    def _rule(out_k: str, taps: list[tuple[int, list[str], int]], bias: float) -> None:
        col = idx[out_k]
        for k_pos, chs, val in taps:
            pre_w[k_pos, [idx[c] for c in chs], col] = val
        pre_b[col] = bias

    _rule("P_ESC_DQ", [(2, ["E_DQ"], 1), (1, ["E_BSL"], 1), (0, ["E_BSL"], -1)], -1.5)
    _rule("P_CHAR_DQ", [(2, ["E_DQ"], 1), (1, ["E_SQ"], 1), (3, ["E_SQ"], 1)], -2.5)
    _rule("P_ESC_SQ", [(2, ["E_SQ"], 1), (1, ["E_BSL"], 1), (0, ["E_BSL"], -1)], -1.5)
    _rule("P_CHAR_SQ", [(2, ["E_SQ"], 1), (1, ["E_DQ", "E_AMP", "E_LT"], 1)], -1.5)
    _rule("P_APOS_SQ", [(1, ["E_ALPHA"], 1), (2, ["E_SQ"], 1), (3, ["E_ALPHA"], 1), (4, ["E_SQ"], -1)], -2.5)
    _rule("P_ESC_BQ", [(2, ["E_BQ"], 1), (1, ["E_BSL"], 1), (0, ["E_BSL"], -1)], -1.5)

    _rule("P_TDQ", [(1, ["E_DQ"], 1), (2, ["E_DQ"], 1), (3, ["E_DQ"], 1)], -2.5)
    _rule("P_TSQ", [(1, ["E_SQ"], 1), (2, ["E_SQ"], 1), (3, ["E_SQ"], 1)], -2.5)

    _rule("P_SLASH2", [(2, ["E_SL"], 1), (3, ["E_SL"], 1), (1, ["E_COL", "E_STAR", "E_DQ", "E_SQ"], -1)], -1.5)
    _rule("P_BLK_OPEN", [(2, ["E_SL"], 1), (3, ["E_STAR"], 1)], -1.5)
    _rule("P_BLK_CLOSE", [(1, ["E_STAR"], 1), (2, ["E_SL"], 1), (0, ["E_SL"], -1)], -1.5)
    _rule("P_HASH_COMM", [(2, ["E_HASH"], 1), (1, ["E_NS"], -1), (3, ["E_LBK", "E_LBR", "E_DQ", "E_SQ"], -1)], -0.5)
    _rule("P_BANG_LEAD", [(2, ["E_BANG"], 1), (3, ["E_EQ", "E_NS"], -1)], -0.5)

    eq_prev_bad = [
        "E_EQ", "E_BANG", "E_LT", "E_GT", "E_PLUS", "E_MIN",
        "E_STAR", "E_SL", "E_PCT", "E_AMP", "E_PIPE", "E_CAR",
    ]
    _rule("P_EQ_BAD", [(1, eq_prev_bad, 1), (3, ["E_EQ", "E_GT"], 1)], -0.5)
    _rule("P_ADD_EQ", [(1, ["E_PLUS"], 1), (2, ["E_EQ"], 1)], -1.5)
    _rule("P_SUB_EQ", [(1, ["E_MIN"], 1), (2, ["E_EQ"], 1)], -1.5)
    _rule("P_OTHER_COMP", [(1, ["E_STAR", "E_SL", "E_PCT", "E_AMP", "E_PIPE", "E_CAR"], 1), (2, ["E_EQ"], 1)], -1.5)
    _rule("P_INC", [(1, ["E_PLUS"], 1), (2, ["E_PLUS"], 1)], -1.5)
    _rule("P_DEC", [(1, ["E_MIN"], 1), (2, ["E_MIN"], 1)], -1.5)
    _rule("P_DBL_BRK", [(1, ["E_RBK"], 1), (2, ["E_LBK"], 1)], -1.5)
    _rule("P_ARITH", [(2, ["E_STAR", "E_SL", "E_PCT"], 1), (1, ["E_SL", "E_STAR"], -1), (3, ["E_SL", "E_STAR"], -1)], -0.5)
    _rule("P_COLON_SINGLE", [(2, ["E_COL"], 1), (1, ["E_COL"], -1), (3, ["E_COL", "E_EQ"], -1)], -0.5)
    _rule("P_SHIFT_OP", [(1, ["E_LT"], 1), (2, ["E_LT"], 1)], -1.5)

    trits["b0.pre_conv_w"] = pre_w
    vecs["b0.pre_conv_b"] = pre_b
    return d_e, d_pre, idx


def _build_b0_prefixes_and_gate1(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
    d_e: int,
    d_pre: int,
    idx: dict[str, int],
) -> tuple[int, dict[str, int]]:
    d_x1 = d_e + d_pre
    off_p = d_e
    (
        c1_dq, c1_sq, c1_bq, c1_ns,
        c1_paren, c1_brack, c1_bopen, c1_bclose,
    ) = range(8)
    d_p1 = 8

    pref1_w = np.zeros((d_x1, d_p1), dtype=np.int8)
    pref1_w[idx["E_DQ"], c1_dq] = 1
    pref1_w[[off_p + idx["P_ESC_DQ"], off_p + idx["P_CHAR_DQ"]], c1_dq] = -1
    pref1_w[idx["E_SQ"], c1_sq] = 1
    pref1_w[[off_p + idx["P_ESC_SQ"], off_p + idx["P_CHAR_SQ"], off_p + idx["P_APOS_SQ"]], c1_sq] = -1
    pref1_w[idx["E_BQ"], c1_bq] = 1
    pref1_w[off_p + idx["P_ESC_BQ"], c1_bq] = -1
    pref1_w[idx["E_NS"], c1_ns] = 1
    pref1_w[idx["E_LP"], c1_paren] = 1
    pref1_w[idx["E_RP"], c1_paren] = -1
    pref1_w[idx["E_LBK"], c1_brack] = 1
    pref1_w[idx["E_RBK"], c1_brack] = -1
    pref1_w[off_p + idx["P_BLK_OPEN"], c1_bopen] = 1
    pref1_w[off_p + idx["P_BLK_CLOSE"], c1_bclose] = 1
    trits["b0.pref1_w"] = pref1_w

    off_c1 = d_x1
    n_dq_saw, n_sq_saw, n_bq_saw = 12, 12, 6
    g_map: dict[str, int] = {
        "n_dq": n_dq_saw,
        "n_sq": n_sq_saw,
        "n_bq": n_bq_saw,
        "G1_DQ_SAW": 0,
        "G1_SQ_SAW": n_dq_saw,
        "G1_BQ_SAW": n_dq_saw + n_sq_saw,
    }
    base_g = n_dq_saw + n_sq_saw + n_bq_saw
    g_tail = (
        "G1_IND_SP", "G1_FIRST_NS", "G1_LEAD_RBRACE",
        "G1_COMM_Q0", "G1_LEAD_BANG", "G1_LEAD_PCT", "G1_LEAD_COMM",
        "G1_PAR_HI", "G1_PAR_LO",
        "G1_BRK_HI", "G1_BRK_LO",
        "G1_BCM_HI", "G1_BCM_LO",
        "G1_PLAIN_EQ_CAND", "G1_ASSIGN_CAND",
        "G1_ADD_STEP_CAND", "G1_SUB_STEP_CAND", "G1_COMP_CAND",
    )
    for i, name in enumerate(g_tail):
        g_map[name] = base_g + i
    d_g1 = base_g + len(g_tail)

    gate1_w = np.zeros((d_x1 + d_p1, d_g1), dtype=np.int8)
    gate1_s = np.ones((d_g1,), dtype=np.float32)
    gate1_b = np.zeros((d_g1,), dtype=np.float32)

    for c_src, g_base, count in (
        (c1_dq, g_map["G1_DQ_SAW"], n_dq_saw),
        (c1_sq, g_map["G1_SQ_SAW"], n_sq_saw),
        (c1_bq, g_map["G1_BQ_SAW"], n_bq_saw),
    ):
        for k in range(count):
            sc = 2.0 if k > 0 else 1.0
            gate1_w[off_c1 + c_src, g_base + k] = 1
            gate1_s[g_base + k] = sc
            gate1_b[g_base + k] = -float(k) * sc

    lead_pairs = (
        ([idx["E_SP"]], "G1_IND_SP"),
        ([idx["E_NS"]], "G1_FIRST_NS"),
        ([idx["E_RBR"]], "G1_LEAD_RBRACE"),
        ([off_p + idx["P_BANG_LEAD"]], "G1_LEAD_BANG"),
        ([idx["E_PCT"]], "G1_LEAD_PCT"),
        (
            [
                off_p + idx["P_SLASH2"], off_p + idx["P_HASH_COMM"],
                off_p + idx["P_BLK_OPEN"], off_p + idx["P_BANG_LEAD"], idx["E_PCT"],
            ],
            "G1_LEAD_COMM",
        ),
    )
    for pos_cols, dst in lead_pairs:
        gate1_w[pos_cols, g_map[dst]] = 1
        gate1_w[off_c1 + c1_ns, g_map[dst]] = -1

    gate1_w[[off_p + idx["P_SLASH2"], off_p + idx["P_HASH_COMM"]], g_map["G1_COMM_Q0"]] = 1
    gate1_w[[off_c1 + c1_dq, off_c1 + c1_sq, off_c1 + c1_bq], g_map["G1_COMM_Q0"]] = -1

    gate1_w[off_c1 + c1_paren, [g_map["G1_PAR_HI"], g_map["G1_PAR_LO"]]] = 1
    gate1_b[[g_map["G1_PAR_HI"], g_map["G1_PAR_LO"]]] = [0.0, -1.0]
    gate1_w[off_c1 + c1_brack, [g_map["G1_BRK_HI"], g_map["G1_BRK_LO"]]] = 1
    gate1_b[[g_map["G1_BRK_HI"], g_map["G1_BRK_LO"]]] = [0.0, -1.0]
    gate1_w[off_c1 + c1_bopen, [g_map["G1_BCM_HI"], g_map["G1_BCM_LO"]]] = 1
    gate1_w[off_c1 + c1_bclose, [g_map["G1_BCM_HI"], g_map["G1_BCM_LO"]]] = -1
    gate1_b[[g_map["G1_BCM_HI"], g_map["G1_BCM_LO"]]] = [0.0, -1.0]

    # Exact clamped paren depth is subtracted in fuse_w rather than raw c1_paren.
    gate1_w[idx["E_EQ"], g_map["G1_PLAIN_EQ_CAND"]] = 1
    gate1_w[off_p + idx["P_EQ_BAD"], g_map["G1_PLAIN_EQ_CAND"]] = -1
    gate1_w[[off_p + idx["P_ADD_EQ"], off_p + idx["P_INC"]], g_map["G1_ADD_STEP_CAND"]] = 1
    gate1_w[[off_p + idx["P_SUB_EQ"], off_p + idx["P_DEC"]], g_map["G1_SUB_STEP_CAND"]] = 1
    gate1_w[off_p + idx["P_OTHER_COMP"], g_map["G1_COMP_CAND"]] = 1
    gate1_w[
        [
            idx["E_EQ"], off_p + idx["P_ADD_EQ"], off_p + idx["P_SUB_EQ"],
            off_p + idx["P_OTHER_COMP"], off_p + idx["P_INC"], off_p + idx["P_DEC"],
        ],
        g_map["G1_ASSIGN_CAND"],
    ] = 1
    gate1_w[off_p + idx["P_EQ_BAD"], g_map["G1_ASSIGN_CAND"]] = -1

    trits["b0.gate1_w"] = (gate1_w, gate1_s)
    vecs["b0.gate1_b"] = gate1_b

    pref2_w = np.zeros((d_g1, 2), dtype=np.int8)
    pref2_w[[g_map["G1_COMM_Q0"], g_map["G1_LEAD_BANG"], g_map["G1_LEAD_PCT"]], 0] = 1
    pref2_w[g_map["G1_ASSIGN_CAND"], 1] = 1
    trits["b0.pref2_w"] = pref2_w
    return d_g1, g_map


def _build_block0(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    d_e, d_pre, idx = _build_b0_tok_and_preconv(trits, vecs)
    d_g1, g_map = _build_b0_prefixes_and_gate1(trits, vecs, d_e, d_pre, idx)

    d_x1 = d_e + d_pre
    off_p = d_e
    off_g1 = d_x1
    off_c2 = d_x1 + d_g1
    d_fuse_in = off_c2 + 2
    c2_in_lcomm, c2_after_assign = 0, 1

    cell_names = (
        "CELL_CODE", "CELL_LHS", "CELL_RHS", "CELL_SUBSCRIPT",
        "CELL_IND_SP", "CELL_NS",
        "CELL_LBRACE", "CELL_RBRACE", "CELL_LEAD_RBRACE",
        "CELL_PLAIN_EQ", "CELL_ADD_STEP", "CELL_SUB_STEP", "CELL_OTHER_COMP",
        "CELL_ARITH_OP", "CELL_DBL_BRK",
        "CELL_BLK_OPEN", "CELL_BLK_CLOSE", "CELL_TDQ", "CELL_TSQ",
        "CELL_LPAREN", "CELL_COLON_SINGLE", "CELL_LEAD_COMM", "CELL_SEMI",
        "CELL_STMT_KW", "CELL_TOP_PLUS", "CELL_TOP_MINUS",
        "CELL_LHS_LBK", "CELL_ONE", "CELL_RHS_OTHER_TOK",
    )
    c_idx = {name: i for i, name in enumerate(cell_names)}
    d_cell = len(cell_names)

    fuse_w = np.zeros((d_fuse_in, d_cell), dtype=np.int8)
    fuse_b = np.zeros((d_cell,), dtype=np.float32)

    def _sub_quote_and_comm(col_i: int) -> None:
        for base_k, cnt_k in (("G1_DQ_SAW", "n_dq"), ("G1_SQ_SAW", "n_sq"), ("G1_BQ_SAW", "n_bq")):
            base = g_map[base_k]
            for k in range(g_map[cnt_k]):
                fuse_w[off_g1 + base + k, col_i] = -1 if (k % 2 == 0) else 1
        fuse_w[off_c2 + c2_in_lcomm, col_i] = -1
        fuse_w[off_g1 + g_map["G1_BCM_HI"], col_i] = -1
        fuse_w[off_g1 + g_map["G1_BCM_LO"], col_i] = 1
        fuse_w[off_p + idx["P_BLK_OPEN"], col_i] = -1

    def _sub_paren(col_i: int) -> None:
        fuse_w[off_g1 + g_map["G1_PAR_HI"], col_i] = -1
        fuse_w[off_g1 + g_map["G1_PAR_LO"], col_i] = 1

    def _sub_brack(col_i: int) -> None:
        fuse_w[off_g1 + g_map["G1_BRK_HI"], col_i] = -1
        fuse_w[off_g1 + g_map["G1_BRK_LO"], col_i] = 1

    fuse_w[idx["E_ACT"], c_idx["CELL_CODE"]] = 1
    _sub_quote_and_comm(c_idx["CELL_CODE"])

    fuse_w[idx["E_ACT"], c_idx["CELL_LHS"]] = 1
    _sub_quote_and_comm(c_idx["CELL_LHS"])
    _sub_paren(c_idx["CELL_LHS"])
    _sub_brack(c_idx["CELL_LHS"])
    fuse_w[off_c2 + c2_after_assign, c_idx["CELL_LHS"]] = -1

    fuse_w[off_c2 + c2_after_assign, c_idx["CELL_RHS"]] = 1
    _sub_quote_and_comm(c_idx["CELL_RHS"])

    fuse_w[off_g1 + g_map["G1_BRK_HI"], c_idx["CELL_SUBSCRIPT"]] = 1
    fuse_w[off_g1 + g_map["G1_BRK_LO"], c_idx["CELL_SUBSCRIPT"]] = -1
    _sub_quote_and_comm(c_idx["CELL_SUBSCRIPT"])
    fuse_w[[idx["E_LBK"], idx["E_RBK"]], c_idx["CELL_SUBSCRIPT"]] = -1

    fuse_w[off_g1 + g_map["G1_IND_SP"], c_idx["CELL_IND_SP"]] = 1
    fuse_w[idx["E_NS"], c_idx["CELL_NS"]] = 1
    fuse_w[off_g1 + g_map["G1_LEAD_RBRACE"], c_idx["CELL_LEAD_RBRACE"]] = 1
    fuse_w[off_g1 + g_map["G1_LEAD_COMM"], c_idx["CELL_LEAD_COMM"]] = 1

    code_gated_single = (
        ([idx["E_LBR"]], "CELL_LBRACE"),
        ([idx["E_RBR"]], "CELL_RBRACE"),
        ([off_p + idx["P_ARITH"], off_p + idx["P_SHIFT_OP"]], "CELL_ARITH_OP"),
        ([off_p + idx["P_DBL_BRK"]], "CELL_DBL_BRK"),
        ([idx["E_LP"]], "CELL_LPAREN"),
        ([off_p + idx["P_COLON_SINGLE"]], "CELL_COLON_SINGLE"),
        ([idx["E_SEMI"]], "CELL_SEMI"),
        ([idx["E_ONE"]], "CELL_ONE"),
    )
    for src_rows, dst_name in code_gated_single:
        col_i = c_idx[dst_name]
        fuse_w[src_rows, col_i] = 1
        _sub_quote_and_comm(col_i)

    for src_g1, dst_name in (
        ("G1_PLAIN_EQ_CAND", "CELL_PLAIN_EQ"),
        ("G1_ADD_STEP_CAND", "CELL_ADD_STEP"),
        ("G1_SUB_STEP_CAND", "CELL_SUB_STEP"),
        ("G1_COMP_CAND", "CELL_OTHER_COMP"),
    ):
        col_i = c_idx[dst_name]
        fuse_w[off_g1 + g_map[src_g1], col_i] = 1
        _sub_paren(col_i)
        _sub_quote_and_comm(col_i)

    # Multiline comment and docstring delimiters immune to opposing quotes and line comments.
    blk_cols = [c_idx["CELL_BLK_OPEN"], c_idx["CELL_BLK_CLOSE"]]
    fuse_w[off_p + idx["P_BLK_OPEN"], c_idx["CELL_BLK_OPEN"]] = 1
    fuse_w[off_p + idx["P_BLK_CLOSE"], c_idx["CELL_BLK_CLOSE"]] = 1
    fuse_w[off_p + idx["P_TDQ"], c_idx["CELL_TDQ"]] = 1
    fuse_w[off_p + idx["P_TSQ"], c_idx["CELL_TSQ"]] = 1
    for k in range(g_map["n_dq"]):
        sgn = -1 if (k % 2 == 0) else 1
        fuse_w[off_g1 + g_map["G1_DQ_SAW"] + k, [*blk_cols, c_idx["CELL_TSQ"]]] = sgn
    for k in range(g_map["n_sq"]):
        sgn = -1 if (k % 2 == 0) else 1
        fuse_w[off_g1 + g_map["G1_SQ_SAW"] + k, [*blk_cols, c_idx["CELL_TDQ"]]] = sgn
    fuse_w[off_c2 + c2_in_lcomm, [*blk_cols, c_idx["CELL_TDQ"], c_idx["CELL_TSQ"]]] = -1

    # Statement-level keyword mask outside quotes, comments, parens, and brackets.
    fuse_w[idx["E_ACT"], c_idx["CELL_STMT_KW"]] = 1
    _sub_quote_and_comm(c_idx["CELL_STMT_KW"])
    _sub_paren(c_idx["CELL_STMT_KW"])
    _sub_brack(c_idx["CELL_STMT_KW"])

    # Top-level '+' and '-' outside parens, brackets, quotes, comments (excludes slice/call +/-).
    for sym_k, excl_p, dst_name in (
        ("E_PLUS", "P_INC", "CELL_TOP_PLUS"),
        ("E_MIN", "P_DEC", "CELL_TOP_MINUS"),
    ):
        col_i = c_idx[dst_name]
        fuse_w[idx[sym_k], col_i] = 1
        fuse_w[off_p + idx[excl_p], col_i] = -1
        _sub_paren(col_i)
        _sub_brack(col_i)
        _sub_quote_and_comm(col_i)

    # Subscript '[' on LHS before statement assignment (filters array/dict element writes).
    col_lhs_lbk = c_idx["CELL_LHS_LBK"]
    fuse_w[idx["E_LBK"], col_lhs_lbk] = 1
    fuse_w[off_c2 + c2_after_assign, col_lhs_lbk] = -1
    _sub_paren(col_lhs_lbk)
    _sub_quote_and_comm(col_lhs_lbk)

    # Non-space tokens other than literal '1' and statement delimiters (detects non-unit steps).
    col_other = c_idx["CELL_RHS_OTHER_TOK"]
    fuse_w[idx["E_NS"], col_other] = 1
    fuse_w[
        [
            idx["E_ONE"], idx["E_EQ"], idx["E_SEMI"], idx["E_RBR"],
            off_p + idx["P_INC"], off_p + idx["P_DEC"],
        ],
        col_other,
    ] = -1
    _sub_quote_and_comm(col_other)

    trits["b0.fuse_w"] = fuse_w
    vecs["b0.fuse_b"] = fuse_b

    # Line pooling -> R[0:29] (10 col_sum + 15 col_max + 2 max-conv + 2 sum-conv).
    col_sum_w = np.zeros((d_cell, 10), dtype=np.int8)
    col_sum_s = np.ones((10,), dtype=np.float32)
    col_sum_w[c_idx["CELL_IND_SP"], 0] = 1
    col_sum_s[0] = INDENT_SCALE
    col_sum_w[c_idx["CELL_LBRACE"], 1] = 1
    col_sum_w[c_idx["CELL_RBRACE"], 1] = -1
    for out_i, src_k in (
        (2, "CELL_ARITH_OP"),
        (3, "CELL_BLK_OPEN"),
        (4, "CELL_BLK_CLOSE"),
        (5, "CELL_TDQ"),
        (6, "CELL_TSQ"),
        (7, "CELL_SEMI"),
        (8, "CELL_CODE"),
    ):
        col_sum_w[c_idx[src_k], out_i] = 1
    col_sum_s[8] = 0.01
    col_sum_w[
        [
            c_idx["CELL_PLAIN_EQ"], c_idx["CELL_ADD_STEP"],
            c_idx["CELL_SUB_STEP"], c_idx["CELL_OTHER_COMP"],
        ],
        9,
    ] = 1

    col_max_w = np.zeros((d_cell, 15), dtype=np.int8)
    max_srcs = (
        "CELL_CODE", "CELL_NS", "CELL_LEAD_RBRACE", "CELL_LBRACE", "CELL_RBRACE",
        "CELL_PLAIN_EQ", "CELL_ADD_STEP", "CELL_SUB_STEP", "CELL_OTHER_COMP",
        "CELL_DBL_BRK", "CELL_LPAREN", "CELL_COLON_SINGLE", "CELL_LEAD_COMM",
    )
    for j, src_k in enumerate(max_srcs):
        col_max_w[c_idx[src_k], j] = 1
    col_max_w[
        [
            c_idx["CELL_PLAIN_EQ"], c_idx["CELL_ADD_STEP"],
            c_idx["CELL_SUB_STEP"], c_idx["CELL_OTHER_COMP"],
        ],
        13,
    ] = 1
    col_max_w[c_idx["CELL_LHS_LBK"], 14] = 1

    # Single K=1 conv bank on {0, 1}-clamped cells gives bounded {0, 1} RHS flags.
    rhs_conv_w = np.zeros((1, d_cell, 4), dtype=np.int8)
    rhs_conv_w[0, [c_idx["CELL_RHS"], c_idx["CELL_TOP_PLUS"]], 0] = 1
    rhs_conv_w[0, [c_idx["CELL_RHS"], c_idx["CELL_TOP_MINUS"]], 1] = 1
    rhs_conv_w[0, [c_idx["CELL_RHS"], c_idx["CELL_ONE"]], 2] = 1
    rhs_conv_w[0, [c_idx["CELL_RHS"], c_idx["CELL_RHS_OTHER_TOK"]], 3] = 1
    rhs_conv_b = np.array([-1.5, -1.5, -1.5, -1.5], dtype=np.float32)

    trits["b0.col_sum_w"] = (col_sum_w, col_sum_s)
    trits["b0.col_max_w"] = col_max_w
    trits["b0.rhs_conv_w"] = rhs_conv_w
    vecs["b0.rhs_conv_b"] = rhs_conv_b

    return {
        "id": "b0_syntax_grid",
        "type": "byte_conv_prefix",
        "grid_cols": GRID_COLS,
        "mask_pad": True,
        "tok_emb": "b0.tok_emb",
        "pre_conv_w": "b0.pre_conv_w",
        "pre_conv_b": "b0.pre_conv_b",
        "pre_conv_act": "step",
        "pref1_w": "b0.pref1_w",
        "pref1_exclusive": True,
        "gate1_w": "b0.gate1_w",
        "gate1_b": "b0.gate1_b",
        "gate1_act": "relu",
        "pref2_w": "b0.pref2_w",
        "pref2_exclusive": False,
        "fuse_w": "b0.fuse_w",
        "fuse_b": "b0.fuse_b",
        "fuse_act": "clamp01",
        "cell_out": "cells",
        "col_sum_w": "b0.col_sum_w",
        "col_sum_act": "linear",
        "col_max_w": "b0.col_max_w",
        "col_max_act": "linear",
        "conv_banks": [
            {"w": "b0.rhs_conv_w", "b": "b0.rhs_conv_b", "act": "step", "pool": "max"},
        ],
        "out_offset": 0,
        "out_dim": 29,
        "residual": False,
    }


# ---------------------------------------------------------------------------
# Blocks 1a-1f: sparse_assoc (Syntax Roles, Capabilities & Key Hashing)
# ---------------------------------------------------------------------------

def _build_sparse_blocks(
    luts: dict[str, np.ndarray],
    sparse_tables: dict[str, Any],
) -> list[dict[str, Any]]:
    lut_fold = wsp.make_lut(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_",
        case_fold=True,
    )
    lut_key = wsp.make_lut(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.",
        case_fold=False,
    )
    luts["lut.ident_fold"] = lut_fold
    luts["lut.ident_key"] = lut_key

    # Syntax keywords -> R[29:39] (10 channels)
    syn_vocab: dict[int, list[str]] = {
        0: ["def", "function", "func", "fn", "sub", "fun", "program", "subroutine", "procedure"],
        1: ["for", "while", "until", "loop", "do", "each", "reverse_each"],
        2: ["for"],
        3: [
            "if", "elif", "elsif", "else", "switch", "case",
            "match", "when", "select", "unless", "default",
        ],
        4: ["class", "struct", "interface", "enum", "trait", "impl", "namespace", "module", "object"],
        5: [
            "class", "struct", "interface", "enum", "typedef", "namespace", "module",
            "package", "trait", "impl", "union", "import", "include", "require",
            "require_relative", "using", "pragma", "derive", "dataclass",
        ],
        6: ["const", "constexpr", "final", "readonly", "val"],
        7: ["end", "endif", "enddo", "endselect", "endfunction", "endprogram"],
        8: ["try", "except", "catch", "finally", "rescue"],
        9: ["while", "until", "loop"],
    }

    syn_entries: dict[int, dict[int, int]] = {}
    for ch, words in syn_vocab.items():
        for word in words:
            h = wsp.hash_token(word, lut_fold)
            syn_entries.setdefault(h, {})[ch] = 10
    sparse_tables["sp.syntax"] = wsp.build_sparse_table(syn_entries, out_dim=10, scale=0.1)

    # Architectural capabilities -> R[39:44] (5 channels).
    # `struct` sits in CAP_PARSE alongside `unpack`/`pack` so `struct.unpack(...)`
    # counts as one binary-parse phase rather than two orthogonal phases.
    cap_vocab: dict[int, list[str]] = {
        0: [
            "open", "close", "fopen", "fclose", "fgets", "fread", "fwrite", "read", "write",
            "readfilesync", "writefilesync", "readfile", "writefile", "read_to_string",
            "read_line", "write_all", "appendfile", "ifstream", "ofstream", "getline", "is_open",
            "argv", "argc", "command_argument_count", "get_command_argument",
            "stdin", "stdout", "stderr", "error_unit", "input_unit", "newunit",
            "fetch", "http", "socket", "listen", "connect", "send", "recv",
            "unlink", "mkdir", "rename", "getenv", "environ", "sql", "query", "commit",
            "print", "println", "eprintln", "eprint", "printf", "fprintf", "fprint", "fprintln",
            "console", "cerr", "cout", "cin", "clog", "puts", "fputs", "fscanf",
            "logger", "logging", "subprocess", "popen",
        ],
        1: ["exit", "stop", "die", "abort", "panic", "fatal"],
        2: [
            "parse", "parsefloat", "parseint", "json", "csv", "xml", "yaml", "toml",
            "loads", "dumps", "marshal", "unmarshal", "stringify",
            "decode", "encode", "struct", "unpack", "pack",
            "split", "splitlines", "split_whitespace", "split_once",
            "strip", "trim", "trimspace", "trimprefix", "trim_start", "trim_end",
            "chomp", "gsub", "substr", "substring", "sscanf", "scanf",
            "atoi", "atof", "strtol", "strtod", "strtoul", "strtoll", "strtof",
            "stod", "stoi", "stof", "stoll", "stoul", "strconv", "from_str", "from_utf8",
            "stringstream", "istringstream", "ostringstream", "strtok", "bufio", "newscanner",
            "regex", "regexp", "utf8", "ascii", "ebcdic", "cp37", "base64",
            "from_be_bytes", "from_le_bytes", "adjustl", "len_trim",
            "iostat", "newreader", "sprintf", "dictreader", "unquote",
        ],
        3: [
            "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "exp", "expm1", "log", "log1p", "log10", "log2", "pow", "fabs", "floor", "ceil",
            "fma", "ldexp", "frexp", "erf", "lgamma", "mean", "median", "sigma", "variance",
            "stdev", "pstdev", "pvariance", "quantile", "percentile",
            "norm", "dot", "cross", "matrix", "fft", "ifft", "solve", "eigen", "clamp", "lerp",
            "rms", "energy", "safe_db", "linspace", "zeros", "steering", "coupling",
            "quantize", "isfinite", "isnan", "isinf", "math", "cmath", "hypot", "convolve",
            "crc", "hmac", "sha256", "dijkstra", "bfs", "dfs", "reduce",
        ],
        4: [
            "report", "summary", "payload", "response", "status",
            "warnings", "diagnostics", "frames", "records", "metrics",
            "headers", "export", "serialize", "publish", "dispatch",
            "quarantine", "quarantined", "checkpoint", "throttle",
            "backoff", "retries", "any_failed",
        ],
    }

    cap_entries: dict[int, dict[int, int]] = {}
    for ch, words in cap_vocab.items():
        for word in words:
            h = wsp.hash_token(word, lut_fold)
            cap_entries.setdefault(h, {})[ch] = 10

    for a, b in (("sys", "exit"), ("os", "exit"), ("process", "exit"), ("std", "exit")):
        cap_entries.setdefault(wsp.hash_ngram([a, b], lut_fold), {})[1] = 10
    for a, b in (
        ("sys", "stderr"), ("sys", "stdout"), ("sys", "argv"),
        ("os", "stderr"), ("file", "read"), ("file", "write"),
    ):
        cap_entries.setdefault(wsp.hash_ngram([a, b], lut_fold), {})[0] = 10

    sparse_tables["sp.caps"] = wsp.build_sparse_table(cap_entries, out_dim=5, scale=0.1)

    return [
        {
            "id": "b1a_syntax_kw",
            "type": "sparse_assoc",
            "mode": "token_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 23,
            "mask_threshold": 0.5,
            "lut": "lut.ident_fold",
            "table": "sp.syntax",
            "ngram_orders": [1],
            "reduce": "max",
            "out_act": "clamp01",
            "out_offset": 29,
            "out_dim": 10,
            "residual": False,
        },
        {
            "id": "b1b_cap_phases",
            "type": "sparse_assoc",
            "mode": "token_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 0,
            "mask_threshold": 0.5,
            "lut": "lut.ident_fold",
            "table": "sp.caps",
            "ngram_orders": [1, 2],
            "reduce": "max",
            "out_act": "clamp01",
            "out_offset": 39,
            "out_dim": 5,
            "residual": False,
        },
        {
            "id": "b1c_lhs_key",
            "type": "sparse_assoc",
            "mode": "key_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 1,
            "mask_threshold": 0.5,
            "lut": "lut.ident_key",
            "select": "last",
            "num_keys": 1,
            "num_buckets": KEY_BUCKETS,
            "out_offset": 44,
            "out_dim": 1,
            "residual": False,
        },
        {
            "id": "b1d_rhs_self_cmp",
            "type": "sparse_assoc",
            "mode": "key_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 2,
            "mask_threshold": 0.5,
            "lut": "lut.ident_key",
            "select": "unique_first",
            "num_keys": 6,
            "num_buckets": KEY_BUCKETS,
            "compare_in_offset": 44,
            "compare_in_dim": 1,
            "out_offset": 45,
            "out_dim": 7,
            "residual": False,
        },
        {
            "id": "b1e_loop_hdr_keys",
            "type": "sparse_assoc",
            "mode": "key_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 0,
            "mask_threshold": 0.5,
            "lut": "lut.ident_key",
            "select": "unique_first",
            "num_keys": 5,
            "num_buckets": KEY_BUCKETS,
            "out_offset": 52,
            "out_dim": 5,
            "residual": False,
        },
        {
            "id": "b1f_subscript_keys",
            "type": "sparse_assoc",
            "mode": "key_hash",
            "grid_cols": GRID_COLS,
            "mask_bus": "cells",
            "mask_channel": 3,
            "mask_threshold": 0.5,
            "lut": "lut.ident_key",
            "select": "unique_first",
            "num_keys": 3,
            "num_buckets": KEY_BUCKETS,
            "out_offset": 57,
            "out_dim": 3,
            "residual": False,
        },
    ]


# ---------------------------------------------------------------------------
# Block 1g: feature_assoc — Derived Per-Line Flags -> R[60:71] (11 regs)
# ---------------------------------------------------------------------------

def _build_block1g_flags(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    n_in = 60
    n_h = 17
    n_out = 11

    key_w = np.zeros((n_in, n_h), dtype=np.int8)
    key_b = np.zeros((n_h,), dtype=np.float32)
    val_w = np.zeros((n_h, n_out), dtype=np.int8)

    def _k(h_i: int, pos: list[int], neg: list[int], thr: float) -> None:
        if pos:
            key_w[pos, h_i] = 1
        if neg:
            key_w[neg, h_i] = -1
        key_b[h_i] = -thr

    # 0..2: Triple-quote odd toggles & union
    _k(0, [5], [], 0.5)
    _k(1, [5], [], 1.5)
    val_w[0, 0] = 1
    val_w[1, 0] = -1

    _k(2, [6], [], 0.5)
    _k(3, [6], [], 1.5)
    val_w[2, 1] = 1
    val_w[3, 1] = -1
    val_w[[0, 2], 2] = 1

    # 3..5: Block comment open/close
    _k(4, [3], [4], 0.5)
    val_w[4, 3] = 1
    _k(5, [4], [3], 0.5)
    val_w[5, 4] = 1
    _k(6, [3], [], 0.5)
    val_w[6, 5] = 1

    # 6: F_IS_FN_HDR (keyword header OR C/C++/Java top-level signature)
    _k(7, [29], [36, 22], 0.5)
    _k(8, [20, 13], [0, 30, 32, 34, 23, 22, 36, 37], 2.0 - HALF_SPACE)
    val_w[[7, 8], 6] = 1

    # 7: F_HAS_ASSIGN
    _k(9, [15, 16, 17, 18], [], 0.5)
    val_w[9, 7] = 1

    # 8: F_HAS_STEP_OR_SELF (add/sub steps or plain self-update with top-level add/sub)
    _k(10, [16, 17], [], 0.5)
    _k(11, [15, 51, 25], [], 2.5)
    _k(12, [15, 51, 26], [], 2.5)
    val_w[[10, 11, 12], 8] = 1

    # 9: F_HAS_COMP_OR_SELF (step, other compound, or arithmetic self-update)
    _k(13, [18], [], 0.5)
    val_w[[10, 11, 12, 13], 9] = 1

    # 10: F_NONUNIT_OR_DEC (decrements or non-unit forward jumps; excludes single unit +1 steps)
    _k(14, [17], [], 0.5)
    _k(15, [16, 28], [], 1.5)
    _k(16, [15, 51, 25], [27], 2.5)
    val_w[[12, 14, 15, 16], 10] = 1

    trits["b1g.key_w"] = key_w
    vecs["b1g.key_b"] = key_b
    trits["b1g.val_w"] = val_w

    return {
        "id": "b1g_line_flags",
        "type": "sparse_assoc",
        "mode": "feature_assoc",
        "in_offset": 0,
        "in_dim": n_in,
        "key_w": "b1g.key_w",
        "key_b": "b1g.key_b",
        "key_act": "step",
        "val_w": "b1g.val_w",
        "out_act": "clamp01",
        "out_offset": 60,
        "out_dim": n_out,
        "residual": False,
    }


# ---------------------------------------------------------------------------
# Block 2: looped_state — Multiline Masking & Scope/Loop/Branch FSM -> R[71:83]
# ---------------------------------------------------------------------------

def _build_block2_scope_fsm(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    in_dim = 71
    s_dim = 10
    off_s = in_dim

    (
        S_ML_DQ, S_ML_SQ, S_ML_BC,
        S_IN_FN, S_FN_IND,
        S_IN_LOOP, S_LOOP_IND, S_LOOP_FOR,
        S_IN_BR, S_BR_IND,
    ) = range(s_dim)

    (
        H_INDENT, H_DQ_ODD, H_DQ_ENTER, H_SQ_ODD, H_SQ_ENTER,
        H_BC_OPEN, H_BC_CLOSE, H_EXEC_OK,
        H_FN_EXIT_RBRACE, H_FN_EXIT_END, H_FN_EXIT_CLASS,
        H_FN_ENTER_FRESH, H_FN_ENTER_SIB,
        H_LOOP_HDR_EXEC, H_LOOP_FOR_EXEC, H_LOOP_EXIT,
        H_LOOP_ENTER_NEW, H_LOOP_ENTER_RE,
        H_LOOP_FOR_ENTER_NEW, H_LOOP_FOR_ENTER_RE,
        H_BR_HDR_EXEC, H_BR_EXIT, H_BR_ENTER_NEW, H_BR_ENTER_RE,
        H_IN_LOOP_BODY, H_IN_BR_BODY, H_IN_BR_IN_LOOP, H_SL_BR_IN_LOOP,
        H_VALID_WRITE, H_VALID_LOOP_MUT,
    ) = range(30)
    h_dim = 30

    h_w = np.zeros((in_dim + s_dim, h_dim), dtype=np.int8)
    h_s = np.ones((h_dim,), dtype=np.float32)
    h_b = np.zeros((h_dim,), dtype=np.float32)

    def _bin(col: int, pos: list[int], neg: list[int], thr: float, sc: float = 4.0) -> None:
        if pos:
            h_w[pos, col] = 1
        if neg:
            h_w[neg, col] = -1
        h_s[col] = sc
        h_b[col] = -thr * sc

    h_w[0, H_INDENT] = 1
    h_w[60, H_DQ_ODD] = 1
    _bin(H_DQ_ENTER, [60], [off_s + S_ML_DQ], 0.5)
    h_w[61, H_SQ_ODD] = 1
    _bin(H_SQ_ENTER, [61], [off_s + S_ML_SQ], 0.5)
    h_w[63, H_BC_OPEN] = 1
    h_w[64, H_BC_CLOSE] = 1

    exec_neg = [22, 62, 65, off_s + S_ML_DQ, off_s + S_ML_SQ, off_s + S_ML_BC]
    _bin(H_EXEC_OK, [10], exec_neg, 0.5)

    # Function exit and entry transitions.
    _bin(H_FN_EXIT_RBRACE, [10, off_s + S_IN_FN, 12, off_s + S_FN_IND], [*exec_neg, 0], 3.0 - HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(
        H_FN_EXIT_END,
        [10, off_s + S_IN_FN, 36, off_s + S_FN_IND],
        [*exec_neg, 0, off_s + S_IN_LOOP, off_s + S_IN_BR],
        3.0 - HALF_SPACE,
        sc=IND_GATE_SCALE,
    )
    _bin(
        H_FN_EXIT_CLASS,
        [10, off_s + S_IN_FN, 33, off_s + S_FN_IND],
        [*exec_neg, 0, 36],
        3.0 - HALF_SPACE,
        sc=IND_GATE_SCALE,
    )
    _bin(H_FN_ENTER_FRESH, [10, 66], [*exec_neg, off_s + S_IN_FN], 1.5)
    _bin(H_FN_ENTER_SIB, [10, 66, off_s + S_IN_FN, off_s + S_FN_IND], [*exec_neg, 0], 3.0 - HALF_SPACE, sc=IND_GATE_SCALE)

    # Loop and branch transitions.
    _bin(H_LOOP_HDR_EXEC, [10, 30], [*exec_neg, 36], 1.5)
    _bin(H_LOOP_FOR_EXEC, [10, 31], [*exec_neg, 36], 1.5)
    _bin(H_LOOP_EXIT, [10, off_s + S_IN_LOOP, off_s + S_LOOP_IND], [*exec_neg, 0], 2.0 - HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(H_LOOP_ENTER_NEW, [10, 30], [*exec_neg, 36, off_s + S_IN_LOOP], 1.5)
    _bin(H_LOOP_ENTER_RE, [10, 30, off_s + S_IN_LOOP, off_s + S_LOOP_IND], [*exec_neg, 36, 0], 3.0 - HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(H_LOOP_FOR_ENTER_NEW, [10, 31], [*exec_neg, 36, off_s + S_IN_LOOP], 1.5)
    _bin(H_LOOP_FOR_ENTER_RE, [10, 31, off_s + S_IN_LOOP, off_s + S_LOOP_IND], [*exec_neg, 36, 0], 3.0 - HALF_SPACE, sc=IND_GATE_SCALE)

    _bin(H_BR_HDR_EXEC, [10, 32], [*exec_neg, 36], 1.5)
    _bin(H_BR_EXIT, [10, off_s + S_IN_BR, off_s + S_BR_IND], [*exec_neg, 0], 2.0 - HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(H_BR_ENTER_NEW, [10, 32], [*exec_neg, 36, off_s + S_IN_BR], 1.5)
    _bin(H_BR_ENTER_RE, [10, 32, off_s + S_IN_BR, off_s + S_BR_IND], [*exec_neg, 36, 0], 3.0 - HALF_SPACE, sc=IND_GATE_SCALE)

    # Active body & mutation indicators.
    # H_VALID_WRITE negates R[24] (has_lhs_lbk) so subscript/dict writes do not
    # inflate scalar mutable-scope entanglement.
    _bin(H_IN_LOOP_BODY, [10, off_s + S_IN_LOOP, 0], [*exec_neg, off_s + S_LOOP_IND, 30, 36], 2.0 + HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(H_IN_BR_BODY, [10, off_s + S_IN_BR, 0], [*exec_neg, off_s + S_BR_IND, 36], 2.0 + HALF_SPACE, sc=IND_GATE_SCALE)
    _bin(
        H_IN_BR_IN_LOOP,
        [10, off_s + S_IN_LOOP, off_s + S_IN_BR, 0],
        [*exec_neg, off_s + S_BR_IND, 30, 36],
        3.0 + HALF_SPACE,
        sc=IND_GATE_SCALE,
    )
    _bin(
        H_SL_BR_IN_LOOP,
        [10, off_s + S_IN_LOOP, 32, 0],
        [*exec_neg, off_s + S_LOOP_IND, 30, 36],
        3.0 + HALF_SPACE,
        sc=IND_GATE_SCALE,
    )
    _bin(H_VALID_WRITE, [10, off_s + S_IN_FN, 67], [*exec_neg, 24, 30, 34, 35, 66], 2.5)
    _bin(H_VALID_LOOP_MUT, [10, off_s + S_IN_LOOP, 67, 0], [*exec_neg, off_s + S_LOOP_IND, 30, 34, 36], 3.0 + HALF_SPACE, sc=IND_GATE_SCALE)

    trits["b2.h_w"] = (h_w, h_s)
    vecs["b2.h_b"] = h_b

    fn_exits = [H_FN_EXIT_RBRACE, H_FN_EXIT_END, H_FN_EXIT_CLASS]

    keep_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    keep_b = np.ones((s_dim,), dtype=np.float32)
    keep_w[H_DQ_ODD, S_ML_DQ] = -1
    keep_w[H_SQ_ODD, S_ML_SQ] = -1
    keep_w[H_BC_CLOSE, S_ML_BC] = -1
    keep_w[[*fn_exits, H_FN_ENTER_SIB], S_IN_FN] = -1
    keep_w[[*fn_exits, H_FN_ENTER_FRESH, H_FN_ENTER_SIB], S_FN_IND] = -1
    keep_w[[H_LOOP_EXIT, *fn_exits, H_FN_ENTER_SIB], S_IN_LOOP] = -1
    keep_w[[H_LOOP_EXIT, H_LOOP_ENTER_NEW, H_LOOP_ENTER_RE, *fn_exits, H_FN_ENTER_SIB], S_LOOP_IND] = -1
    keep_w[[H_LOOP_EXIT, H_LOOP_ENTER_NEW, H_LOOP_ENTER_RE, *fn_exits, H_FN_ENTER_SIB], S_LOOP_FOR] = -1
    keep_w[[H_BR_EXIT, H_LOOP_HDR_EXEC, H_LOOP_EXIT, *fn_exits, H_FN_ENTER_SIB], S_IN_BR] = -1
    keep_w[[H_BR_EXIT, H_BR_ENTER_NEW, H_BR_ENTER_RE, H_LOOP_HDR_EXEC, H_LOOP_EXIT, *fn_exits, H_FN_ENTER_SIB], S_BR_IND] = -1
    trits["b2.keep_w"] = keep_w
    vecs["b2.keep_b"] = keep_b

    upd_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    upd_b = np.zeros((s_dim,), dtype=np.float32)
    upd_w[H_DQ_ENTER, S_ML_DQ] = 1
    upd_w[H_SQ_ENTER, S_ML_SQ] = 1
    upd_w[H_BC_OPEN, S_ML_BC] = 1

    upd_w[[H_FN_ENTER_FRESH, H_FN_ENTER_SIB], S_IN_FN] = 1
    upd_w[[H_INDENT, H_FN_ENTER_FRESH, H_FN_ENTER_SIB], S_FN_IND] = 1
    upd_b[S_FN_IND] = -1.0

    upd_w[[H_LOOP_ENTER_NEW, H_LOOP_ENTER_RE], S_IN_LOOP] = 1
    upd_w[[H_INDENT, H_LOOP_ENTER_NEW, H_LOOP_ENTER_RE], S_LOOP_IND] = 1
    upd_b[S_LOOP_IND] = -1.0
    upd_w[[H_LOOP_FOR_ENTER_NEW, H_LOOP_FOR_ENTER_RE], S_LOOP_FOR] = 1

    upd_w[[H_BR_ENTER_NEW, H_BR_ENTER_RE], S_IN_BR] = 1
    upd_w[[H_INDENT, H_BR_ENTER_NEW, H_BR_ENTER_RE], S_BR_IND] = 1
    upd_b[S_BR_IND] = -1.0
    trits["b2.upd_w"] = upd_w
    vecs["b2.upd_b"] = upd_b

    off_h = s_dim
    out_w = np.zeros((s_dim + h_dim, 12), dtype=np.int8)
    out_w[off_h + H_EXEC_OK, 0] = 1
    out_w[S_IN_FN, 1] = 1
    out_w[[off_h + x for x in (*fn_exits, H_FN_ENTER_FRESH, H_FN_ENTER_SIB)], 2] = 1

    out_w[S_IN_LOOP, 3] = 1
    out_w[off_h + H_IN_LOOP_BODY, 4] = 1
    out_w[off_h + H_LOOP_HDR_EXEC, 5] = 1
    out_w[off_h + H_LOOP_FOR_EXEC, 6] = 1
    out_w[[off_h + H_IN_BR_BODY, off_h + H_BR_HDR_EXEC], 7] = 1
    out_w[[off_h + H_IN_BR_IN_LOOP, off_h + H_SL_BR_IN_LOOP], 8] = 1
    out_w[S_LOOP_FOR, 9] = 1
    out_w[off_h + H_VALID_WRITE, 10] = 1
    out_w[off_h + H_VALID_LOOP_MUT, 11] = 1
    trits["b2.out_w"] = out_w

    return {
        "id": "b2_scope_fsm",
        "type": "looped_state",
        "in_offset": 0,
        "in_dim": in_dim,
        "out_offset": 71,
        "out_dim": 12,
        "residual": False,
        "state_dim": s_dim,
        "state_min": 0.0,
        "state_max": 1.0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b2.h_w",
        "h_b": "b2.h_b",
        "h_act": "clamp01",
        "keep_w": "b2.keep_w",
        "keep_b": "b2.keep_b",
        "keep_act": "clamp01",
        "upd_w": "b2.upd_w",
        "upd_b": "b2.upd_b",
        "upd_act": "relu",
        "out_sources": ["state", "h"],
        "out_w": "b2.out_w",
        "out_act": "clamp01",
    }


# ---------------------------------------------------------------------------
# Block 3: looped_state(slots) — Circuit 1: mutable_scope_entanglement -> R[83:88]
# ---------------------------------------------------------------------------

def _build_block3_entanglement(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    in_off = 44
    in_dim = 39
    s_dim = 1
    slot_dim = 3
    m_dim = 6
    off_m = in_dim + s_dim

    x_comp = 69 - in_off
    x_in_fn = 72 - in_off
    x_fn_rst = 73 - in_off
    x_br_in_lp = 79 - in_off
    x_write = 81 - in_off

    h_dim = 6
    (
        H_VALID_WRITE, H_KEEP_SLOTS, H_REASSIGN, H_COMP_MUT,
        H_BL_REASSIGN, H_BL_COMP,
    ) = range(h_dim)

    h_w = np.zeros((in_dim + s_dim + m_dim, h_dim), dtype=np.int8)
    h_s = np.ones((h_dim,), dtype=np.float32)
    h_b = np.zeros((h_dim,), dtype=np.float32)

    h_w[x_write, H_VALID_WRITE] = 1
    h_w[x_in_fn, H_KEEP_SLOTS] = 1
    h_w[x_fn_rst, H_KEEP_SLOTS] = -1
    h_s[H_KEEP_SLOTS], h_b[H_KEEP_SLOTS] = 2.0, -1.0

    # Track scalar reassignments and compound updates inside conditional branches of loops.
    for col, rows, thr in (
        (H_REASSIGN, [x_write, off_m + 0], 1.5),
        (H_COMP_MUT, [x_write, x_comp], 1.5),
        (H_BL_REASSIGN, [x_write, off_m + 0, x_br_in_lp], 2.5),
        (H_BL_COMP, [x_write, x_comp, x_br_in_lp], 2.5),
    ):
        h_w[rows, col] = 1
        h_s[col] = 2.0
        h_b[col] = -thr * 2.0

    trits["b3.h_w"] = (h_w, h_s)
    vecs["b3.h_b"] = h_b

    sk_w = np.zeros((h_dim, slot_dim), dtype=np.int8)
    sk_w[H_KEEP_SLOTS, :] = 1
    sv_w = np.zeros((h_dim, slot_dim), dtype=np.int8)
    sv_w[H_VALID_WRITE, 0] = 1
    sv_w[[H_REASSIGN, H_COMP_MUT], 1] = 1
    sv_w[[H_BL_REASSIGN, H_BL_COMP], 2] = 1
    trits["b3.sk_w"] = sk_w
    trits["b3.sv_w"] = sv_w

    keep_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    keep_w[H_KEEP_SLOTS, 0] = 1
    upd_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    upd_w[[H_BL_REASSIGN, H_BL_COMP], 0] = 1
    trits["b3.keep_w"] = keep_w
    trits["b3.upd_w"] = upd_w

    out_w = np.zeros((s_dim + m_dim + h_dim, 5), dtype=np.int8)
    off_mp = s_dim
    off_ho = s_dim + m_dim
    out_w[off_mp + 4, 0] = 1
    out_w[off_mp + 5, 1] = 1
    out_w[0, 2] = 1
    out_w[[off_ho + H_REASSIGN, off_ho + H_COMP_MUT], 3] = 1
    out_w[off_mp + 3, 4] = 1
    trits["b3.out_w"] = out_w

    return {
        "id": "b3_entanglement_slots",
        "type": "looped_state",
        "in_offset": in_off,
        "in_dim": in_dim,
        "out_offset": 83,
        "out_dim": 5,
        "residual": False,
        "state_dim": s_dim,
        "state_min": 0.0,
        "state_max": 32.0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b3.h_w",
        "h_b": "b3.h_b",
        "h_act": "clamp01",
        "keep_w": "b3.keep_w",
        "keep_act": "clamp01",
        "upd_w": "b3.upd_w",
        "upd_act": "clamp01",
        "slots": {
            "num_slots": ENT_SLOTS,
            "slot_dim": slot_dim,
            "read_key_regs": [0],
            "read_reduce": "max",
            "slot_summary": ["nonzero_count"],
            "write_key_regs": [0],
            "slot_mode": "max",
            "slot_min": 0.0,
            "slot_max": 1.0,
            "slot_keep_w": "b3.sk_w",
            "slot_keep_act": "clamp01",
            "slot_val_w": "b3.sv_w",
            "slot_val_act": "clamp01",
        },
        "out_sources": ["state", "m_post", "h"],
        "out_w": "b3.out_w",
        "out_act": "linear",
    }


# ---------------------------------------------------------------------------
# Blocks 4a, 4b, 4c: looped_state(slots) — Circuit 2: cursor mutation -> R[88:95]
# ---------------------------------------------------------------------------

def _build_block4_cursor_blocks(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    in_off = 44
    in_dim = 39
    x_exec = 71 - in_off
    x_lp_any = 74 - in_off
    x_lp_hdr = 76 - in_off
    x_lp_for = 77 - in_off

    # Block 4a: Loop header variable slot memory -> R[88:90]
    h4a_w = np.zeros((in_dim + 2, 3), dtype=np.int8)
    h4a_w[x_lp_any, 0] = 1
    h4a_w[x_lp_hdr, 1] = 1
    h4a_w[x_lp_for, 2] = 1
    sk4a_w = np.zeros((3, 2), dtype=np.int8)
    sk4a_w[0, :] = 1
    sv4a_w = np.zeros((3, 2), dtype=np.int8)
    sv4a_w[1, 0] = 1
    sv4a_w[2, 1] = 1
    out4a_w = np.eye(2, dtype=np.int8)
    trits["b4a.h_w"] = h4a_w
    trits["b4a.sk_w"] = sk4a_w
    trits["b4a.sv_w"] = sv4a_w
    trits["b4a.out_w"] = out4a_w

    blk4a = {
        "id": "b4a_loop_ctrl_slots",
        "type": "looped_state",
        "in_offset": in_off,
        "in_dim": in_dim,
        "out_offset": 88,
        "out_dim": 2,
        "residual": False,
        "state_dim": 0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b4a.h_w",
        "h_act": "clamp01",
        "slots": {
            "num_slots": CUR_SLOTS,
            "slot_dim": 2,
            "read_key_regs": [0],
            "read_reduce": "max",
            "slot_summary": [],
            "write_key_regs": [8, 9, 10, 11, 12],
            "slot_mode": "max",
            "slot_min": 0.0,
            "slot_max": 1.0,
            "slot_keep_w": "b4a.sk_w",
            "slot_keep_act": "clamp01",
            "slot_val_w": "b4a.sv_w",
            "slot_val_act": "clamp01",
        },
        "out_sources": ["m_prev"],
        "out_w": "b4a.out_w",
        "out_act": "clamp01",
    }

    # Block 4b: Subscript `[...]` cursor slot memory -> R[90:91]
    h4b_w = np.zeros((in_dim + 1, 2), dtype=np.int8)
    h4b_s = np.array([1.0, 2.0], dtype=np.float32)
    h4b_b = np.array([0.0, -3.0], dtype=np.float32)
    h4b_w[x_lp_any, 0] = 1
    h4b_w[[x_lp_any, x_exec], 1] = 1
    trits["b4b.h_w"] = (h4b_w, h4b_s)
    vecs["b4b.h_b"] = h4b_b
    trits["b4b.sk_w"] = np.array([[1], [0]], dtype=np.int8)
    trits["b4b.sv_w"] = np.array([[0], [1]], dtype=np.int8)
    trits["b4b.out_w"] = np.array([[1]], dtype=np.int8)

    blk4b = {
        "id": "b4b_cursor_sub_slots",
        "type": "looped_state",
        "in_offset": in_off,
        "in_dim": in_dim,
        "out_offset": 90,
        "out_dim": 1,
        "residual": False,
        "state_dim": 0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b4b.h_w",
        "h_b": "b4b.h_b",
        "h_act": "clamp01",
        "slots": {
            "num_slots": CUR_SLOTS,
            "slot_dim": 1,
            "read_key_regs": [0],
            "read_reduce": "max",
            "slot_summary": [],
            "write_key_regs": [13, 14, 15],
            "slot_mode": "max",
            "slot_min": 0.0,
            "slot_max": 1.0,
            "slot_keep_w": "b4b.sk_w",
            "slot_keep_act": "clamp01",
            "slot_val_w": "b4b.sv_w",
            "slot_val_act": "clamp01",
        },
        "out_sources": ["m_post"],
        "out_w": "b4b.out_w",
        "out_act": "clamp01",
    }

    # Block 4c: Per-variable loop mutation-site tracker & calibrated trigger -> R[91:95]
    off4c = 15
    dim4c = 76
    m4c = 2
    off_m = dim4c

    r_add = 16 - off4c
    r_sub = 17 - off4c
    r_dbrk = 19 - off4c
    r_klhs = 44 - off4c
    r_stsf = 68 - off4c
    r_nonu = 70 - off4c
    r_lany = 74 - off4c
    r_bril = 79 - off4c
    r_lmut = 82 - off4c
    r_lctr = 88 - off4c
    r_fctr = 89 - off4c
    r_csub = 90 - off4c

    (
        H_KEEP,
        H_STEP_MUT,
        H_BR_MUT_ST,
        H_TRIG_FOR,
        H_TRIG_LCTRL_NU,
        H_TRIG_CSUB_NU,
        H_TRIG_DBRK_ADD,
        H_TRIG_DBRK_SUB,
        H_TRIG_MULTI_LC,
        H_TRIG_MULTI_CS,
    ) = range(10)
    h4c_dim = 10

    h4c_w = np.zeros((dim4c + m4c, h4c_dim), dtype=np.int8)
    h4c_s = np.full((h4c_dim,), 2.0, dtype=np.float32)
    h4c_b = np.zeros((h4c_dim,), dtype=np.float32)
    h4c_w[r_lany, H_KEEP] = 1
    h4c_s[H_KEEP], h4c_b[H_KEEP] = 1.0, 0.0

    and_specs = (
        (H_STEP_MUT, [r_lmut, r_stsf], 1.5),
        (H_BR_MUT_ST, [r_lmut, r_bril, r_stsf], 2.5),
        (H_TRIG_FOR, [r_bril, r_lmut, r_fctr, r_stsf], 3.5),
        (H_TRIG_LCTRL_NU, [r_bril, r_lmut, r_lctr, r_nonu], 3.5),
        (H_TRIG_CSUB_NU, [r_bril, r_lmut, r_csub, r_nonu], 3.5),
        (H_TRIG_DBRK_ADD, [r_bril, r_dbrk, r_add], 2.5),
        (H_TRIG_DBRK_SUB, [r_bril, r_dbrk, r_sub], 2.5),
        (H_TRIG_MULTI_LC, [r_bril, r_lmut, r_lctr, r_stsf, off_m + 1], 4.5),
        (H_TRIG_MULTI_CS, [r_bril, r_lmut, r_csub, r_stsf, off_m + 1], 4.5),
    )
    for col, rows, thr in and_specs:
        h4c_w[rows, col] = 1
        h4c_b[col] = -thr * 2.0

    trits["b4c.h_w"] = (h4c_w, h4c_s)
    vecs["b4c.h_b"] = h4c_b

    sk4c_w = np.zeros((h4c_dim, 2), dtype=np.int8)
    sk4c_w[H_KEEP, :] = 1
    sv4c_w = np.zeros((h4c_dim, 2), dtype=np.int8)
    sv4c_w[H_STEP_MUT, 0] = 1
    sv4c_w[H_BR_MUT_ST, 1] = 1
    trits["b4c.sk_w"] = sk4c_w
    trits["b4c.sv_w"] = sv4c_w

    out4c_w = np.zeros((m4c + h4c_dim, 4), dtype=np.int8)
    out4c_w[0, 0] = 1
    out4c_w[1, 1] = 1
    out4c_w[
        [
            m4c + H_TRIG_FOR, m4c + H_TRIG_LCTRL_NU, m4c + H_TRIG_CSUB_NU,
            m4c + H_TRIG_DBRK_ADD, m4c + H_TRIG_DBRK_SUB,
        ],
        2,
    ] = 1
    out4c_w[[m4c + H_TRIG_MULTI_LC, m4c + H_TRIG_MULTI_CS], 3] = 1
    trits["b4c.out_w"] = out4c_w

    blk4c = {
        "id": "b4c_cursor_mut_trigger",
        "type": "looped_state",
        "in_offset": off4c,
        "in_dim": dim4c,
        "out_offset": 91,
        "out_dim": 4,
        "residual": False,
        "state_dim": 0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b4c.h_w",
        "h_b": "b4c.h_b",
        "h_act": "clamp01",
        "slots": {
            "num_slots": CUR_SLOTS,
            "slot_dim": 2,
            "read_key_regs": [r_klhs],
            "read_reduce": "max",
            "slot_summary": [],
            "write_key_regs": [r_klhs],
            "slot_mode": "max",
            "slot_min": 0.0,
            "slot_max": 1.0,
            "slot_keep_w": "b4c.sk_w",
            "slot_keep_act": "clamp01",
            "slot_val_w": "b4c.sv_w",
            "slot_val_act": "clamp01",
        },
        "out_sources": ["m_post", "h"],
        "out_w": "b4c.out_w",
        "out_act": "linear",
    }
    return [blk4a, blk4b, blk4c]


# ---------------------------------------------------------------------------
# Block 5: looped_state — Circuit 3: phase_interleaved_monolith -> R[95:103]
# ---------------------------------------------------------------------------

def _build_block5_monolith(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    off5 = 2
    dim5 = 78
    s_dim = 13
    off_s = dim5

    x_arith = 2 - off5
    x_br = 32 - off5
    x_end = 36 - off5
    x_io = 39 - off5
    x_exit = 40 - off5
    x_parse = 41 - off5
    x_comp = 42 - off5
    x_pack = 43 - off5
    x_exec = 71 - off5
    x_infn = 72 - off5
    x_rst = 73 - off5
    x_lpbd = 75 - off5

    (
        S_LINES, S_BR, S_IO, S_PARSE, S_COMP, S_PACK, S_EXIT,
        S_LIO, S_LPARSE, S_LCOMP, S_LPACK, S_HASPREV, S_SW,
    ) = range(s_dim)

    (
        H_KEEP_FN, H_EXEC_FN, H_BR_FN,
        H_IO_FN, H_PARSE_FN, H_COMP_KW, H_COMP_ARITH, H_PACK_FN, H_EXIT_FN,
        H_SW_IO, H_SW_PARSE, H_SW_COMP, H_SW_PACK,
    ) = range(13)
    h_dim = 13

    h_w = np.zeros((dim5 + s_dim, h_dim), dtype=np.int8)
    h_s = np.full((h_dim,), 2.0, dtype=np.float32)
    h_b = np.zeros((h_dim,), dtype=np.float32)

    gate_specs = (
        (H_KEEP_FN, [x_infn], [x_rst], 0.5),
        (H_EXEC_FN, [x_exec, x_infn], [x_rst], 1.5),
        (H_BR_FN, [x_exec, x_infn, x_br], [x_end, x_rst], 2.5),
        (H_IO_FN, [x_exec, x_infn, x_io], [x_rst], 2.5),
        (H_PARSE_FN, [x_exec, x_infn, x_parse], [x_rst], 2.5),
        (H_COMP_KW, [x_exec, x_infn, x_comp], [x_rst], 2.5),
        (H_COMP_ARITH, [x_exec, x_infn, x_lpbd, x_arith], [x_rst], 4.5),
        (H_PACK_FN, [x_exec, x_infn, x_pack], [x_rst], 2.5),
        (H_EXIT_FN, [x_exec, x_infn, x_exit], [x_rst], 2.5),
        (H_SW_IO, [x_exec, x_infn, off_s + S_HASPREV, x_io], [off_s + S_LIO, x_rst], 3.5),
        (H_SW_PARSE, [x_exec, x_infn, off_s + S_HASPREV, x_parse], [off_s + S_LPARSE, x_rst], 3.5),
        (H_SW_COMP, [x_exec, x_infn, off_s + S_HASPREV, x_comp], [off_s + S_LCOMP, x_rst], 3.5),
        (H_SW_PACK, [x_exec, x_infn, off_s + S_HASPREV, x_pack], [off_s + S_LPACK, x_rst], 3.5),
    )
    for col, pos, neg, thr in gate_specs:
        if pos:
            h_w[pos, col] = 1
        if neg:
            h_w[neg, col] = -1
        h_b[col] = -thr * 2.0

    trits["b5.h_w"] = (h_w, h_s)
    vecs["b5.h_b"] = h_b

    # Clear S_HASPREV on every phase hit before adding +1 so S_HASPREV stays strictly in {0, 1}.
    phase_hs = [H_IO_FN, H_PARSE_FN, H_COMP_KW, H_PACK_FN]
    keep_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    for s_i in range(s_dim):
        keep_w[H_KEEP_FN, s_i] = 1
    for s_latched in (S_LIO, S_LPARSE, S_LCOMP, S_LPACK, S_HASPREV):
        keep_w[phase_hs, s_latched] = -1
    trits["b5.keep_w"] = keep_w

    upd_w = np.zeros((h_dim, s_dim), dtype=np.int8)
    upd_s = np.ones((s_dim,), dtype=np.float32)
    upd_w[H_EXEC_FN, S_LINES] = 1
    upd_s[S_LINES] = LINE_SCALE
    for h_src, s_dst in (
        (H_BR_FN, S_BR),
        (H_IO_FN, S_IO),
        (H_PARSE_FN, S_PARSE),
        (H_PACK_FN, S_PACK),
        (H_EXIT_FN, S_EXIT),
        (H_IO_FN, S_LIO),
        (H_PARSE_FN, S_LPARSE),
        (H_COMP_KW, S_LCOMP),
        (H_PACK_FN, S_LPACK),
    ):
        upd_w[h_src, s_dst] = 1
    upd_w[[H_COMP_KW, H_COMP_ARITH], S_COMP] = 1
    upd_w[phase_hs, S_HASPREV] = 1
    upd_w[[H_SW_IO, H_SW_PARSE, H_SW_COMP, H_SW_PACK], S_SW] = 1
    trits["b5.upd_w"] = (upd_w, upd_s)

    out_w = np.zeros((s_dim, 8), dtype=np.int8)
    for j, s_i in enumerate((S_LINES, S_BR, S_IO, S_PARSE, S_COMP, S_PACK, S_EXIT, S_SW)):
        out_w[s_i, j] = 1
    trits["b5.out_w"] = out_w

    return {
        "id": "b5_monolith_phases",
        "type": "looped_state",
        "in_offset": off5,
        "in_dim": dim5,
        "out_offset": 95,
        "out_dim": 8,
        "residual": False,
        "state_dim": s_dim,
        "state_min": 0.0,
        "state_max": 32.0,
        "direction": "forward",
        "num_passes": 1,
        "h_w": "b5.h_w",
        "h_b": "b5.h_b",
        "h_act": "clamp01",
        "keep_w": "b5.keep_w",
        "keep_act": "clamp01",
        "upd_w": "b5.upd_w",
        "upd_act": "clamp01",
        "out_sources": ["state"],
        "out_w": "b5.out_w",
        "out_act": "linear",
    }


# ---------------------------------------------------------------------------
# Block 5b: feature_assoc — Evidence Synthesis -> R[103:110] (7 regs)
# ---------------------------------------------------------------------------

def _build_block5b_synthesis(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    off = 71
    n_in = 32
    r_exec = 71 - off
    r_infn = 72 - off
    r_dmut = 83 - off
    r_dbrm = 84 - off
    r_mevt = 85 - off
    r_mnow = 86 - off
    r_c2r = 93 - off
    r_c2m = 94 - off
    r_lin = 95 - off
    r_brn = 96 - off
    r_io = 97 - off
    r_prs = 98 - off
    r_cmp = 99 - off
    r_pck = 100 - off
    r_ext = 101 - off
    r_sw = 102 - off

    (
        K_DMUT6, K_DBRM6, K_MEVT10, K_DMUT5, K_EXEC_FN,
        K_MNOW, K_C2_TRIG,
        K_PH_IO, K_PH_PRS, K_PH_CMP, K_PH_PCK, K_PH_EXT2,
        K_LIN16, K_BRN2, K_SW4, K_DBRM5, K_MEVT15, K_LIN24,
    ) = range(18)
    n_h = 18
    n_out = 7

    key_w = np.zeros((n_in, n_h), dtype=np.int8)
    key_b = np.zeros((n_h,), dtype=np.float32)

    key_specs = (
        (K_DMUT6, [r_dmut], 5.5),
        (K_DBRM6, [r_dbrm], 5.5),
        (K_MEVT10, [r_mevt], 9.5),
        (K_DMUT5, [r_dmut], 4.5),
        (K_EXEC_FN, [r_exec, r_infn], 1.5),
        (K_MNOW, [r_mnow], 0.5),
        (K_C2_TRIG, [r_c2r, r_c2m], 0.5),
        (K_PH_IO, [r_io], 1.5),
        (K_PH_PRS, [r_prs], 1.5),
        (K_PH_CMP, [r_cmp], 1.5),
        (K_PH_PCK, [r_pck], 1.5),
        (K_PH_EXT2, [r_ext], 1.5),
        (K_LIN16, [r_lin], 15.5 * LINE_SCALE),
        (K_BRN2, [r_brn], 1.5),
        (K_SW4, [r_sw], 3.5),  # Pigeonhole exact: >=4 true switches across 4 phases proves interleaving.
        (K_DBRM5, [r_dbrm], 4.5),
        (K_MEVT15, [r_mevt], 14.5),
        (K_LIN24, [r_lin], 23.5 * LINE_SCALE),
    )
    for col, rows, thr in key_specs:
        key_w[rows, col] = 1
        key_b[col] = -thr

    val_w = np.zeros((n_h, n_out), dtype=np.int8)
    val_b = np.zeros((n_out,), dtype=np.float32)

    val_w[[K_DMUT6, K_DBRM6, K_MEVT10, K_EXEC_FN], 0] = 1
    val_b[0] = -3.0
    val_w[[K_DMUT5, K_DBRM5, K_MEVT15, K_EXEC_FN], 1] = 1
    val_b[1] = -3.0
    val_w[K_C2_TRIG, 2] = 1
    val_w[[K_PH_IO, K_PH_PRS, K_PH_CMP, K_PH_PCK], 3] = 1
    val_w[[K_LIN24, K_BRN2, K_SW4, K_EXEC_FN], 4] = 1
    val_w[[K_PH_EXT2, K_LIN16, K_BRN2, K_SW4, K_EXEC_FN], 5] = 1
    val_b[5] = -4.0
    val_w[[K_MNOW, K_EXEC_FN], 6] = 1
    val_b[6] = -1.0

    trits["b5b.key_w"] = key_w
    vecs["b5b.key_b"] = key_b
    trits["b5b.val_w"] = val_w
    vecs["b5b.val_b"] = val_b

    return {
        "id": "b5b_evidence_synthesis",
        "type": "sparse_assoc",
        "mode": "feature_assoc",
        "in_offset": off,
        "in_dim": n_in,
        "key_w": "b5b.key_w",
        "key_b": "b5b.key_b",
        "key_act": "step",
        "val_w": "b5b.val_w",
        "val_b": "b5b.val_b",
        "out_act": "relu",
        "out_offset": 103,
        "out_dim": n_out,
        "residual": False,
    }


# ---------------------------------------------------------------------------
# Block 6: banded_attn_readout — Context & 3-Head Readout
# ---------------------------------------------------------------------------

def _build_block6_readout(
    trits: dict[str, Any],
    vecs: dict[str, np.ndarray],
) -> dict[str, Any]:
    d_in = 7
    n_heads = 3
    radius = 8
    win = 2 * radius + 1

    wv = np.zeros((d_in, n_heads), dtype=np.int8)
    wv[[0, 1], 0] = 1
    wv[2, 1] = 1
    wv[5, 2] = 1

    wo = np.zeros((n_heads, d_in), dtype=np.int8)
    wo_s = np.full((d_in,), 0.25, dtype=np.float32)
    wo[0, 0] = 1
    wo[1, 2] = 1
    wo[2, 5] = 1

    b_rel = np.full((n_heads, win), -1e4, dtype=np.float32)
    for off in range(1, 9):
        b_rel[0, off + radius] = 0.0
        b_rel[2, off + radius] = 0.0
    for off in range(-6, 7):
        if off != 0:
            b_rel[1, off + radius] = 0.0
    b_sink = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    ffn1_w = np.zeros((d_in, 6), dtype=np.int8)
    ffn1_b = np.array([-0.60, -0.60, -2.5, -3.5, -1.5, -0.60], dtype=np.float32)
    ffn1_w[[0, 1], 0] = 1
    ffn1_w[2, 1] = 1
    ffn1_w[3, 2] = 1
    ffn1_w[4, 3] = 1
    ffn1_w[3, 4] = 1
    ffn1_w[5, 5] = 1

    ffn2_w = np.zeros((6, d_in), dtype=np.int8)
    ffn2_b = np.zeros((d_in,), dtype=np.float32)
    ffn2_w[0, 0] = 1
    ffn2_w[1, 1] = 1
    ffn2_w[[2, 3], 2] = 1
    ffn2_b[2] = -1.0
    ffn2_w[[4, 5], 3] = 1
    ffn2_b[3] = -1.0

    line_w = np.zeros((d_in, 3), dtype=np.int8)
    line_s = np.array([6.0, 6.0, 6.0], dtype=np.float32)
    line_b = np.array([-3.5, -3.5, -3.5], dtype=np.float32)
    line_w[0, 0] = 1
    line_w[1, 1] = 1
    line_w[[2, 3], 2] = 1

    doc_fr_w = np.zeros((6, 1), dtype=np.int8)
    doc_fr_w[0:3, 0] = 1
    doc_fr_s = np.array([6.0], dtype=np.float32)
    doc_fr_b = np.array([-3.2], dtype=np.float32)

    doc_cl_w = np.zeros((6, 1), dtype=np.int8)
    doc_cl_w[0:3, 0] = -1
    doc_cl_s = np.array([6.0], dtype=np.float32)
    doc_cl_b = np.array([3.2], dtype=np.float32)

    trits["b6.wv"] = wv
    trits["b6.wo"] = (wo, wo_s)
    vecs["b6.b_rel"] = b_rel
    vecs["b6.b_sink"] = b_sink
    trits["b6.ffn1_w"] = ffn1_w
    vecs["b6.ffn1_b"] = ffn1_b
    trits["b6.ffn2_w"] = ffn2_w
    vecs["b6.ffn2_b"] = ffn2_b
    trits["b6.line_w"] = (line_w, line_s)
    vecs["b6.line_b"] = line_b
    trits["b6.doc_fr_w"] = (doc_fr_w, doc_fr_s)
    vecs["b6.doc_fr_b"] = doc_fr_b
    trits["b6.doc_cl_w"] = (doc_cl_w, doc_cl_s)
    vecs["b6.doc_cl_b"] = doc_cl_b

    return {
        "id": "b6_banded_readout",
        "type": "banded_attn_readout",
        "in_offset": 103,
        "in_dim": d_in,
        "out_offset": 103,
        "out_dim": d_in,
        "residual": True,
        "num_heads": n_heads,
        "radius": radius,
        "wv": "b6.wv",
        "wo": "b6.wo",
        "b_rel": "b6.b_rel",
        "b_sink": "b6.b_sink",
        "ffn1_w": "b6.ffn1_w",
        "ffn1_b": "b6.ffn1_b",
        "ffn1_act": "step",
        "ffn2_w": "b6.ffn2_w",
        "ffn2_b": "b6.ffn2_b",
        "ffn2_act": "relu",
        "ffn_residual": False,
        "readout_in_offset": 103,
        "readout_in_dim": d_in,
        "line_w": "b6.line_w",
        "line_b": "b6.line_b",
        "line_act": "sigmoid",
        "head_names": HEAD_NAMES,
        "doc_pool": "max",
        "doc_heads": [
            {
                "name": "overall_friction",
                "pool_mode": "line_probs_mlp",
                "doc2_w": "b6.doc_fr_w",
                "doc2_b": "b6.doc_fr_b",
                "doc2_act": "sigmoid",
            },
            {
                "name": "cleanliness_score",
                "pool_mode": "line_probs_mlp",
                "doc2_w": "b6.doc_cl_w",
                "doc2_b": "b6.doc_cl_b",
                "doc2_act": "sigmoid",
            },
        ],
    }


def compile_behavioral(out_path: str | Path | None = None) -> dict[str, Any]:
    """Compile the calibrated zero-SGD behavioral code-friction pack to `.wsp`."""
    target = Path(out_path) if out_path else DEFAULT_OUT_PATH

    trits: dict[str, Any] = {}
    vecs: dict[str, np.ndarray] = {}
    luts: dict[str, np.ndarray] = {}
    sparse_tables: dict[str, Any] = {}

    blocks: list[dict[str, Any]] = []
    blocks.append(_build_block0(trits, vecs))
    blocks.extend(_build_sparse_blocks(luts, sparse_tables))
    blocks.append(_build_block1g_flags(trits, vecs))
    blocks.append(_build_block2_scope_fsm(trits, vecs))
    blocks.append(_build_block3_entanglement(trits, vecs))
    blocks.extend(_build_block4_cursor_blocks(trits, vecs))
    blocks.append(_build_block5_monolith(trits, vecs))
    blocks.append(_build_block5b_synthesis(trits, vecs))
    blocks.append(_build_block6_readout(trits, vecs))

    manifest = {
        "module_name": "behavioral",
        "grid_cols": GRID_COLS,
        "tab_width": TAB_WIDTH,
        "num_regs": NUM_REGS,
        "blocks": blocks,
    }

    stats = wsp.save(
        manifest,
        {
            "trits": trits,
            "vecs": vecs,
            "luts": luts,
            "sparse_tables": sparse_tables,
        },
        target,
    )
    if stats["size_bytes"] > MAX_BINARY_BYTES:
        raise RuntimeError(
            f"Compiled binary exceeds 16 KiB budget: {stats['size_bytes']} B ({stats['size_kib']} KiB)"
        )
    return stats


def main() -> int:
    stats = compile_behavioral()
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
