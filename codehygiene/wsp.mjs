/** codehygiene v0.8.0 — Zero-dependency pure-JavaScript Float32Array runtime for .wsp packs.
 *
 * Works natively in Node.js (v18.17+) and modern browsers without any npm
 * packages or build step. Matches wsp.py in float32 across all 4 block
 * primitives: byte_conv_prefix, sparse_assoc, looped_state, and
 * banded_attn_readout.
 *
 * Forward execution uses only Float32Array tensor math, 1D convolutions,
 * horizontal prefix sums, elementwise activations, 32-bit FNV-1a hashing with
 * sorted-key CSR table lookups, bounded recurrent/slot updates, and banded
 * relative-offset attention over raw (L, C) Uint8Array byte grids. Zero
 * regexes, zero AST parsing, zero string keyword matching, and zero eval.
 */

export const ABI_VERSION = "microwsp-1.0";
export const DEFAULT_GRID_COLS = 128;
export const DEFAULT_TAB_WIDTH = 2;

const MAX_LOOP_PASSES = 8;
const MAX_KEY_BUCKETS = 16777216;
const MAX_SIMHASH_DIM = 64;
const FNV_OFFSET = 2166136261 >>> 0;
const FNV_PRIME = 16777619 >>> 0;
const HASH_COMBINE_SALT = 0x9e3779b9 >>> 0;
const SKIP_BIGRAM_SALT = 0x517cc1b7 >>> 0;
const SIMHASH_MIX_XOR = 0x85ebca6b >>> 0;
const SIMHASH_MIX_MUL = 0xc2b2ae35 >>> 0;

const REQUIRED_ARCHIVE_KEYS = [
  "manifest",
  "trits",
  "vecs",
  "luts",
  "sp_keys",
  "sp_indptr",
  "sp_cols",
  "sp_vals",
];
const VALID_DIRECTIONS = new Set(["forward", "backward"]);
const VALID_SELECTS = new Set(["first", "last", "unique_first"]);
const VALID_REDUCES = new Set(["sum", "max", "clamp01"]);
const VALID_POOL_MODES = new Set(["mean_max", "line_probs_mlp"]);
const VALID_DOC_POOLS = new Set(["max", "mean", "topk_mean"]);
const VALID_SLOT_MODES = new Set(["accumulate", "overwrite", "max"]);
const VALID_READ_REDUCES = new Set(["max", "sum", "concat"]);
const VALID_BANK_POOLS = new Set(["sum", "max"]);

const POW3 = [1, 3, 9, 27, 81];
const f32 = Math.fround;
const IS_NODE =
  typeof process !== "undefined" &&
  Boolean(process.versions && process.versions.node);

// ---------------------------------------------------------------------------
// Deterministic uint32 Hash Helpers (Bit-Exact with wsp.py)
// ---------------------------------------------------------------------------

export function fnv1aBytes(bytes) {
  let h = FNV_OFFSET;
  for (let i = 0; i < bytes.length; i += 1) {
    h = Math.imul((h ^ bytes[i]) >>> 0, FNV_PRIME) >>> 0;
  }
  return h;
}

export function hashCombine(a, b) {
  const x = Math.imul(((a >>> 0) ^ HASH_COMBINE_SALT) >>> 0, FNV_PRIME) >>> 0;
  return Math.imul((x ^ (b >>> 0)) >>> 0, FNV_PRIME) >>> 0;
}

function hashSkipBigramIds(a, b) {
  return hashCombine(a >>> 0, ((b >>> 0) ^ SKIP_BIGRAM_SALT) >>> 0);
}

// ---------------------------------------------------------------------------
// Front-End Byte Grid Encoder (Bit-Exact with wsp.py)
// ---------------------------------------------------------------------------

function splitRawLines(raw) {
  const lineStarts = [];
  const lineEnds = [];
  let start = 0;
  let skipLf = false;

  for (let idx = 0; idx < raw.length; idx += 1) {
    const b = raw[idx];
    if (skipLf && b === 10) {
      start = idx + 1;
      skipLf = false;
      continue;
    }
    skipLf = false;
    if (b === 10 || b === 13) {
      lineStarts.push(start);
      lineEnds.push(idx);
      start = idx + 1;
      skipLf = b === 13;
    }
  }
  if (start < raw.length) {
    lineStarts.push(start);
    lineEnds.push(raw.length);
  }
  return { lineStarts, lineEnds };
}

function encodeByteRow(raw, start, end, grid, rowOff, cols, tabWidth) {
  let col = 0;
  for (let pos = start; pos < end && col < cols; pos += 1) {
    const b = raw[pos];
    const isTab = b === 9 && tabWidth > 0;
    const step = isTab ? Math.min(cols - col, tabWidth - (col % tabWidth)) : 1;
    if (isTab) {
      grid.fill(32, rowOff + col, rowOff + col + step);
    } else {
      grid[rowOff + col] = b === 0 ? 32 : b;
    }
    col += step;
  }
}

export function encodeByteGrid(
  text,
  cols = DEFAULT_GRID_COLS,
  tabWidth = DEFAULT_TAB_WIDTH
) {
  const raw =
    typeof text === "string" ? new TextEncoder().encode(text) : new Uint8Array(text);
  if (raw.length === 0) {
    return { grid: new Uint8Array(cols), numLines: 1, cols };
  }

  const { lineStarts, lineEnds } = splitRawLines(raw);
  if (lineStarts.length === 0) {
    return { grid: new Uint8Array(cols), numLines: 1, cols };
  }

  const numLines = lineStarts.length;
  const grid = new Uint8Array(numLines * cols);
  for (let r = 0; r < numLines; r += 1) {
    encodeByteRow(raw, lineStarts[r], lineEnds[r], grid, r * cols, cols, tabWidth);
  }
  return { grid, numLines, cols };
}

// ---------------------------------------------------------------------------
// Zero-Dependency ZIP + NPY + 5-Trit Unpacker (Browser & Node)
// ---------------------------------------------------------------------------

function findZipEndOffset(bytes, view) {
  const minOff = Math.max(0, bytes.length - 65557);
  for (let pos = bytes.length - 22; pos >= minOff; pos -= 1) {
    if (
      view.getUint32(pos, true) === 0x06054b50 &&
      pos + 22 + view.getUint16(pos + 20, true) === bytes.length
    ) {
      return pos;
    }
  }
  throw new Error("Invalid .wsp archive: missing ZIP central directory");
}

async function inflateRawBytes(compressed) {
  if (compressed.byteLength === 0) {
    return new Uint8Array(0);
  }
  const stream = new Blob([compressed])
    .stream()
    .pipeThrough(new DecompressionStream("deflate-raw"));
  const buffer = await new Response(stream).arrayBuffer();
  return new Uint8Array(buffer);
}

function extractDescrFromNpyHeader(headerText) {
  let keyPos = headerText.indexOf("'descr'");
  if (keyPos < 0) keyPos = headerText.indexOf('"descr"');
  if (keyPos < 0) {
    throw new Error("Invalid .npy header: missing descr");
  }
  const colonPos = headerText.indexOf(":", keyPos + 7);
  if (colonPos < 0) {
    throw new Error("Invalid .npy header: malformed descr");
  }
  let q1 = -1;
  let quoteChar = "";
  for (let i = colonPos + 1; i < headerText.length; i += 1) {
    const ch = headerText[i];
    if (ch === "'" || ch === '"') {
      q1 = i;
      quoteChar = ch;
      break;
    }
  }
  if (q1 < 0) {
    throw new Error("Invalid .npy header: malformed descr value");
  }
  const q2 = headerText.indexOf(quoteChar, q1 + 1);
  if (q2 < 0) {
    throw new Error("Invalid .npy header: unterminated descr");
  }
  return headerText.slice(q1 + 1, q2);
}

const NPY_READERS = {
  "|u1": (body) => body,
  "<u1": (body) => body,
  u1: (body) => body,
  "|i1": (body) => new Int8Array(body.buffer),
  "<i1": (body) => new Int8Array(body.buffer),
  i1: (body) => new Int8Array(body.buffer),
  "<u2": (body) => new Uint16Array(body.buffer),
  "<i4": (body) => new Int32Array(body.buffer),
  "<u4": (body) => new Uint32Array(body.buffer),
  "<f4": (body) => new Float32Array(body.buffer),
};

function parseNpyArray(bytes) {
  if (
    bytes.length < 10 ||
    bytes[0] !== 0x93 ||
    bytes[1] !== 0x4e ||
    bytes[2] !== 0x55 ||
    bytes[3] !== 0x4d ||
    bytes[4] !== 0x50 ||
    bytes[5] !== 0x59
  ) {
    throw new Error("Invalid .npy entry in .wsp archive: bad magic header");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const major = bytes[6];
  if (major !== 1 && major !== 2 && major !== 3) {
    throw new Error(`Unsupported .npy format version: ${major}`);
  }
  const headerStart = major === 1 ? 10 : 12;
  if (bytes.length < headerStart) {
    throw new Error("Invalid .npy entry in .wsp archive: truncated header");
  }
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const dataOffset = headerStart + headerLen;
  if (dataOffset > bytes.length) {
    throw new Error("Invalid .npy entry in .wsp archive: header exceeds entry size");
  }
  const headerText = new TextDecoder("latin1").decode(bytes.subarray(headerStart, dataOffset));
  const descr = extractDescrFromNpyHeader(headerText);
  const reader = NPY_READERS[descr];
  if (!reader) {
    throw new Error(`Unsupported .npy descriptor in .wsp: ${descr}`);
  }
  const body = new Uint8Array(bytes.subarray(dataOffset));
  return reader(body);
}

export function unpackTrits(tritBuf, shape) {
  const bytes = toUint8View(tritBuf);
  return unpackTritsSlice(bytes, 0, bytes.length, shape, null).dense;
}

function unpackTritsSlice(tritBuf, byteOffset, packedBytes, shape, scaleVec) {
  let numElems = 1;
  for (let i = 0; i < shape.length; i += 1) {
    numElems *= shape[i];
  }
  const dense = new Float32Array(numElems);
  let nonZero = 0;
  let outIdx = 0;
  const scaleLen = scaleVec ? scaleVec.length : 0;

  for (let b = 0; b < packedBytes && outIdx < numElems; b += 1) {
    const byteVal = tritBuf[byteOffset + b];
    for (let slot = 0; slot < 5 && outIdx < numElems; slot += 1) {
      const digit = Math.floor(byteVal / POW3[slot]) % 3;
      const trit = ((digit + 1) % 3) - 1;
      if (trit !== 0) {
        nonZero += 1;
        dense[outIdx] = scaleVec ? f32(trit * scaleVec[outIdx % scaleLen]) : trit;
      }
      outIdx += 1;
    }
  }
  return { dense, nonZero, numElems };
}

function buildSparse2D(dense, rows, cols) {
  const rowOffsets = new Int32Array(rows + 1);
  const colList = [];
  const valList = [];
  for (let r = 0; r < rows; r += 1) {
    rowOffsets[r] = colList.length;
    const base = r * cols;
    for (let c = 0; c < cols; c += 1) {
      const v = dense[base + c];
      if (v !== 0) {
        colList.push(c);
        valList.push(v);
      }
    }
  }
  rowOffsets[rows] = colList.length;
  return {
    kind: "mat2d",
    data: dense,
    rows,
    cols,
    rowOffsets,
    colIndices: Int32Array.from(colList),
    values: Float32Array.from(valList),
    nnz: colList.length,
  };
}

function buildSparseConv(dense, kSize, inCh, outCh) {
  const span = inCh * outCh;
  const taps = [];
  for (let k = 0; k < kSize; k += 1) {
    taps.push(buildSparse2D(dense.subarray(k * span, (k + 1) * span), inCh, outCh));
  }
  return { kind: "conv1d", data: dense, kSize, inCh, outCh, taps };
}

function stripNpySuffix(name) {
  if (name.length >= 4 && name.slice(name.length - 4) === ".npy") {
    return name.slice(0, name.length - 4);
  }
  return name;
}

function toUint8View(bufferOrUint8) {
  if (ArrayBuffer.isView(bufferOrUint8)) {
    return new Uint8Array(
      bufferOrUint8.buffer,
      bufferOrUint8.byteOffset,
      bufferOrUint8.byteLength
    );
  }
  return new Uint8Array(bufferOrUint8);
}

export async function unpackWsp(bufferOrUint8) {
  const bytes = toUint8View(bufferOrUint8);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const eocdPos = findZipEndOffset(bytes, view);
  const entryCount = view.getUint16(eocdPos + 10, true);
  let dirPos = view.getUint32(eocdPos + 16, true);
  const entries = {};
  const decoder = new TextDecoder("utf-8");

  for (let idx = 0; idx < entryCount; idx += 1) {
    const method = view.getUint16(dirPos + 10, true);
    if (method !== 0 && method !== 8) {
      throw new Error(`Unsupported ZIP compression method in .wsp: ${method}`);
    }
    const compSize = view.getUint32(dirPos + 20, true);
    const nameLen = view.getUint16(dirPos + 28, true);
    const extraLen = view.getUint16(dirPos + 30, true);
    const commentLen = view.getUint16(dirPos + 32, true);
    const localPos = view.getUint32(dirPos + 42, true);
    const entryName = decoder.decode(bytes.subarray(dirPos + 46, dirPos + 46 + nameLen));

    const localNameLen = view.getUint16(localPos + 26, true);
    const localExtraLen = view.getUint16(localPos + 28, true);
    const dataStart = localPos + 30 + localNameLen + localExtraLen;
    const rawSlice = bytes.subarray(dataStart, dataStart + compSize);
    const unzipped = method === 8 ? await inflateRawBytes(rawSlice) : rawSlice;
    entries[stripNpySuffix(entryName)] = parseNpyArray(unzipped);
    dirPos += 46 + nameLen + extraLen + commentLen;
  }

  for (let i = 0; i < REQUIRED_ARCHIVE_KEYS.length; i += 1) {
    const key = REQUIRED_ARCHIVE_KEYS[i];
    if (!(key in entries)) {
      throw new Error(`Invalid .wsp archive: missing '${key}'`);
    }
  }

  const manifest = JSON.parse(decoder.decode(entries.manifest));
  if (manifest.abi_version !== ABI_VERSION) {
    throw new Error(`Unsupported ABI version: ${manifest.abi_version}`);
  }

  const tMeta = manifest.tensors;
  const params = {};

  for (const ve of tMeta.vecs || []) {
    const data = entries.vecs.slice(ve.offset, ve.offset + ve.length);
    params[ve.name] = { kind: "vec", data, shape: ve.shape };
  }

  let totalTrits = 0;
  let nonzeroTrits = 0;
  for (const te of tMeta.trits || []) {
    const scaleVec = te.scale ? params[te.scale].data : null;
    const { dense, nonZero, numElems } = unpackTritsSlice(
      entries.trits,
      te.byte_offset,
      te.packed_bytes,
      te.shape,
      scaleVec
    );
    totalTrits += numElems;
    nonzeroTrits += nonZero;
    if (te.shape.length === 3) {
      params[te.name] = buildSparseConv(dense, te.shape[0], te.shape[1], te.shape[2]);
    } else if (te.shape.length === 2) {
      params[te.name] = buildSparse2D(dense, te.shape[0], te.shape[1]);
    } else {
      params[te.name] = { kind: "vec", data: dense, shape: te.shape };
    }
  }

  const luts = {};
  for (const le of tMeta.luts || []) {
    luts[le.name] = entries.luts.slice(le.offset, le.offset + 256);
  }

  const sparseTables = {};
  for (const se of tMeta.sparse_tables || []) {
    const scale = se.scale ? params[se.scale].data : new Float32Array([1.0]);
    sparseTables[se.name] = {
      keys: entries.sp_keys.slice(se.keys_offset, se.keys_offset + se.num_keys),
      indptr: entries.sp_indptr.slice(se.indptr_offset, se.indptr_offset + se.indptr_len),
      cols: entries.sp_cols.slice(se.cols_offset, se.cols_offset + se.nnz),
      vals: entries.sp_vals.slice(se.vals_offset, se.vals_offset + se.nnz),
      outDim: se.out_dim,
      scale,
    };
  }

  return {
    manifest,
    params,
    luts,
    sparseTables,
    stats: {
      size_bytes: bytes.byteLength,
      size_kib: Math.round((bytes.byteLength / 1024.0) * 1000) / 1000,
      total_trits: totalTrits,
      nonzero_trits: nonzeroTrits,
      num_vecs: entries.vecs.length,
      num_sparse_keys: entries.sp_keys.length,
      num_sparse_nnz: entries.sp_cols.length,
      num_blocks: manifest.blocks.length,
    },
  };
}

function isHttpUrl(value) {
  if (typeof value !== "string") return false;
  const head = value.slice(0, 8).toLowerCase();
  return head.slice(0, 7) === "http://" || head === "https://";
}

async function loadNodeModule(name) {
  const spec = `node:${name}`;
  return import(spec);
}

export async function loadWsp(pathOrUrl) {
  if (IS_NODE && !isHttpUrl(pathOrUrl)) {
    const fsPromises = await loadNodeModule("fs/promises");
    const buf = await fsPromises.readFile(pathOrUrl);
    return unpackWsp(buf);
  }
  const resp = await fetch(pathOrUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch .wsp (${resp.status}): ${pathOrUrl}`);
  }
  return unpackWsp(await resp.arrayBuffer());
}

export function inspectWsp(mod) {
  const m = mod.manifest;
  const st = mod.stats;
  const tMeta = m.tensors || {};
  return {
    abi_version: m.abi_version,
    size_bytes: st.size_bytes,
    size_kib: st.size_kib,
    grid_cols: m.grid_cols,
    tab_width: m.tab_width,
    num_regs: m.num_regs,
    num_blocks: m.blocks.length,
    total_trits: st.total_trits,
    nonzero_trits: st.nonzero_trits,
    num_vecs: st.num_vecs,
    num_luts: (tMeta.luts || []).length,
    num_sparse_tables: (tMeta.sparse_tables || []).length,
    num_sparse_keys: st.num_sparse_keys,
    num_sparse_nnz: st.num_sparse_nnz,
    modules: (m.modules || []).map((mi) => ({
      name: mi.name,
      reg_offset: mi.reg_offset,
      reg_dim: mi.reg_dim,
      heads: Array.from(mi.heads || []),
      doc_scores: Array.from(mi.doc_scores || []),
    })),
    blocks: m.blocks.map((blk, idx) => ({
      id: blk.id || `block_${idx}`,
      type: blk.type,
      mode: blk.mode !== undefined ? blk.mode : null,
      module: blk.module !== undefined ? blk.module : null,
      in_offset: blk.in_offset !== undefined ? blk.in_offset : null,
      in_dim: blk.in_dim !== undefined ? blk.in_dim : null,
      out_offset: blk.out_offset !== undefined ? blk.out_offset : null,
      out_dim: blk.out_dim !== undefined ? blk.out_dim : null,
    })),
  };
}

// ---------------------------------------------------------------------------
// Pure Float32 Tensor & Activation Ops
// ---------------------------------------------------------------------------

function applyActScalar(v, name) {
  if (name === "linear") return f32(v);
  if (name === "relu") return v > 0 ? f32(v) : 0;
  if (name === "sigmoid") {
    const c = v < -30 ? -30 : v > 30 ? 30 : v;
    return f32(1.0 / (1.0 + Math.exp(-c)));
  }
  if (name === "tanh") {
    const c = v < -15 ? -15 : v > 15 ? 15 : v;
    return f32(Math.tanh(c));
  }
  if (name === "clamp01") return v <= 0 ? 0 : v >= 1 ? 1 : f32(v);
  if (name === "step") return v > 0 ? 1 : 0;
  if (name === "abs") return v < 0 ? f32(-v) : f32(v);
  if (name === "hard_tanh") return v < -1 ? -1 : v > 1 ? 1 : f32(v);
  throw new Error(`Unknown activation: ${name}`);
}

function applyActInPlace(arr, name) {
  if (name === "linear") return;
  for (let i = 0; i < arr.length; i += 1) {
    arr[i] = applyActScalar(arr[i], name);
  }
}

function matmulRows(x, numRows, mat, biasVec) {
  const inDim = mat.rows;
  const outDim = mat.cols;
  const out = new Float32Array(numRows * outDim);
  if (biasVec) {
    const b = biasVec.data;
    for (let r = 0; r < numRows; r += 1) {
      out.set(b, r * outDim);
    }
  }
  const rowOffsets = mat.rowOffsets;
  const colIndices = mat.colIndices;
  const values = mat.values;

  for (let r = 0; r < numRows; r += 1) {
    const xBase = r * inDim;
    const oBase = r * outDim;
    for (let i = 0; i < inDim; i += 1) {
      const xv = x[xBase + i];
      if (xv === 0) continue;
      const s0 = rowOffsets[i];
      const s1 = rowOffsets[i + 1];
      for (let e = s0; e < s1; e += 1) {
        const c = colIndices[e];
        out[oBase + c] = f32(out[oBase + c] + f32(xv * values[e]));
      }
    }
  }
  return out;
}

function matvecSparse(x, xOffset, mat, biasVec, out) {
  const inDim = mat.rows;
  if (biasVec) {
    out.set(biasVec.data);
  } else {
    out.fill(0);
  }
  const rowOffsets = mat.rowOffsets;
  const colIndices = mat.colIndices;
  const values = mat.values;

  for (let i = 0; i < inDim; i += 1) {
    const xv = x[xOffset + i];
    if (xv === 0) continue;
    const s0 = rowOffsets[i];
    const s1 = rowOffsets[i + 1];
    for (let e = s0; e < s1; e += 1) {
      const c = colIndices[e];
      out[c] = f32(out[c] + f32(xv * values[e]));
    }
  }
}

function accumulateSparseCell(x, xBase, out, oBase, inCh, rowOffsets, colIndices, values) {
  for (let i = 0; i < inCh; i += 1) {
    const xv = x[xBase + i];
    if (xv === 0) continue;
    const s0 = rowOffsets[i];
    const s1 = rowOffsets[i + 1];
    for (let e = s0; e < s1; e += 1) {
      const o = colIndices[e];
      out[oBase + o] = f32(out[oBase + o] + f32(xv * values[e]));
    }
  }
}

function conv1dCols(x, nRows, nCols, conv, biasVec, causal) {
  const inCh = conv.inCh;
  const outCh = conv.outCh;
  const kSize = conv.kSize;
  const out = new Float32Array(nRows * nCols * outCh);
  if (nRows === 0 || nCols === 0) return out;

  if (biasVec) {
    const b = biasVec.data;
    const total = nRows * nCols;
    for (let cell = 0; cell < total; cell += 1) {
      out.set(b, cell * outCh);
    }
  }

  const padL = causal ? kSize - 1 : Math.floor((kSize - 1) / 2);
  for (let k = 0; k < kSize; k += 1) {
    const tap = conv.taps[k];
    if (tap.nnz === 0) continue;
    const shift = k - padL;
    const cStart = shift < 0 ? -shift : 0;
    const cEnd = shift > 0 ? nCols - shift : nCols;
    if (cStart >= cEnd) continue;

    for (let r = 0; r < nRows; r += 1) {
      const rowCellBase = r * nCols;
      for (let c = cStart; c < cEnd; c += 1) {
        accumulateSparseCell(
          x,
          (rowCellBase + c + shift) * inCh,
          out,
          (rowCellBase + c) * outCh,
          inCh,
          tap.rowOffsets,
          tap.colIndices,
          tap.values
        );
      }
    }
  }
  return out;
}

function l2NormSliceInPlace(mat, numRows, stride, s0, s1) {
  const eps = f32(1e-6);
  for (let r = 0; r < numRows; r += 1) {
    const base = r * stride;
    let sq = 0;
    for (let c = s0; c < s1; c += 1) {
      const v = mat[base + c];
      sq = f32(sq + f32(v * v));
    }
    if (sq <= 0) {
      for (let c = s0; c < s1; c += 1) mat[base + c] = 0;
    } else {
      const inv = f32(1.0 / Math.sqrt(f32(sq + eps)));
      for (let c = s0; c < s1; c += 1) {
        mat[base + c] = f32(mat[base + c] * inv);
      }
    }
  }
}

function sliceGridCols(grid, numLines, curCols, targetCols) {
  if (curCols === targetCols) return grid;
  const out = new Uint8Array(numLines * targetCols);
  const copyCols = Math.min(curCols, targetCols);
  for (let r = 0; r < numLines; r += 1) {
    out.set(grid.subarray(r * curCols, r * curCols + copyCols), r * targetCols);
  }
  return out;
}

function computeRowLens(grid, numLines, width) {
  const rowLens = new Int32Array(numLines);
  for (let r = 0; r < numLines; r += 1) {
    const off = r * width;
    let len = width;
    while (len > 0 && grid[off + len - 1] === 0) {
      len -= 1;
    }
    rowLens[r] = len;
  }
  return rowLens;
}

function concatLast(arrays, dims, numItems) {
  let totalDim = 0;
  for (let i = 0; i < dims.length; i += 1) totalDim += dims[i];
  const out = new Float32Array(numItems * totalDim);
  for (let item = 0; item < numItems; item += 1) {
    let dst = item * totalDim;
    for (let a = 0; a < arrays.length; a += 1) {
      const d = dims[a];
      const src = item * d;
      out.set(arrays[a].subarray(src, src + d), dst);
      dst += d;
    }
  }
  return { data: out, dim: totalDim };
}

function writeRegs(regs, numLines, numRegs, outOffset, outDim, feat, residual) {
  for (let r = 0; r < numLines; r += 1) {
    const rBase = r * numRegs + outOffset;
    const fBase = r * outDim;
    if (residual) {
      for (let d = 0; d < outDim; d += 1) {
        regs[rBase + d] = f32(regs[rBase + d] + feat[fBase + d]);
      }
    } else {
      for (let d = 0; d < outDim; d += 1) {
        regs[rBase + d] = feat[fBase + d];
      }
    }
  }
}

function readRegsSlice(regs, numLines, numRegs, inOffset, inDim) {
  const out = new Float32Array(numLines * inDim);
  for (let r = 0; r < numLines; r += 1) {
    out.set(
      regs.subarray(r * numRegs + inOffset, r * numRegs + inOffset + inDim),
      r * inDim
    );
  }
  return out;
}

// ---------------------------------------------------------------------------
// Block Primitive 1: byte_conv_prefix
// ---------------------------------------------------------------------------

function inferCellDim(block, params) {
  if (block.fuse_w) return params[block.fuse_w].cols;
  if (block.gate1_w) return params[block.gate1_w].cols;
  const dE = params[block.tok_emb].cols;
  if (block.pre_conv_w) return dE + params[block.pre_conv_w].outCh;
  return dE;
}

function computeZeroBcpPoolRow(block, params, dCell) {
  const parts = [];
  const dims = [];
  if (block.col_sum_w) {
    const w = params[block.col_sum_w];
    const b = block.col_sum_b ? params[block.col_sum_b] : null;
    const z = b ? Float32Array.from(b.data) : new Float32Array(w.cols);
    applyActInPlace(z, block.col_sum_act || "linear");
    parts.push(z);
    dims.push(w.cols);
  }
  if (block.col_max_w) {
    const w = params[block.col_max_w];
    const b = block.col_max_b ? params[block.col_max_b] : null;
    const z = b ? Float32Array.from(b.data) : new Float32Array(w.cols);
    applyActInPlace(z, block.col_max_act || "linear");
    parts.push(z);
    dims.push(w.cols);
  }
  for (const bank of block.conv_banks || []) {
    const bDim = params[bank.w].outCh;
    parts.push(new Float32Array(bDim));
    dims.push(bDim);
  }
  if (parts.length === 0) return new Float32Array(dCell);
  if (parts.length === 1) return parts[0];
  return concatLast(parts, dims, 1).data;
}

function fillRowsFromTemplate(templateRow, numLines) {
  const dim = templateRow.length;
  const out = new Float32Array(numLines * dim);
  for (let r = 0; r < numLines; r += 1) {
    out.set(templateRow, r * dim);
  }
  return out;
}

function finishBcpLineMlp(block, params, feat, numLines) {
  let cur = feat;
  let curDim = numLines > 0 ? feat.length / numLines : 0;
  if (block.mlp1_w) {
    const w = params[block.mlp1_w];
    const b = block.mlp1_b ? params[block.mlp1_b] : null;
    cur = matmulRows(cur, numLines, w, b);
    applyActInPlace(cur, block.mlp1_act || "relu");
    curDim = w.cols;
  }
  if (block.mlp2_w) {
    const w = params[block.mlp2_w];
    const b = block.mlp2_b ? params[block.mlp2_b] : null;
    cur = matmulRows(cur, numLines, w, b);
    applyActInPlace(cur, block.mlp2_act || "linear");
    curDim = w.cols;
  }
  for (const sl of block.sketch_slices || []) {
    l2NormSliceInPlace(cur, numLines, curDim, sl[0], sl[1]);
  }
  return cur;
}

function linearActAndMask(input, totalCells, wMat, bVec, act, valid) {
  const out = matmulRows(input, totalCells, wMat, bVec);
  applyActInPlace(out, act);
  if (valid) maskCellsInPlace(out, valid, totalCells, wMat.cols);
  return out;
}

function maskCellsInPlace(arr, valid, totalCells, dim) {
  for (let cell = 0; cell < totalCells; cell += 1) {
    if (valid[cell] === 0) {
      const base = cell * dim;
      for (let d = 0; d < dim; d += 1) arr[base + d] = 0;
    }
  }
}

function colPrefix(src, nRows, activeCols, mat, exclusive, valid) {
  const totalCells = nRows * activeCols;
  const outDim = mat.cols;
  const raw = matmulRows(src, totalCells, mat, null);
  const out = new Float32Array(totalCells * outDim);

  for (let r = 0; r < nRows; r += 1) {
    const acc = new Float32Array(outDim);
    for (let c = 0; c < activeCols; c += 1) {
      const cell = r * activeCols + c;
      const off = cell * outDim;
      if (exclusive) {
        if (!valid || valid[cell] !== 0) {
          for (let d = 0; d < outDim; d += 1) out[off + d] = acc[d];
        }
        for (let d = 0; d < outDim; d += 1) acc[d] = f32(acc[d] + raw[off + d]);
      } else {
        for (let d = 0; d < outDim; d += 1) {
          acc[d] = f32(acc[d] + raw[off + d]);
          if (!valid || valid[cell] !== 0) out[off + d] = acc[d];
        }
      }
    }
  }
  return { data: out, dim: outDim };
}

function reduceCellsSum(arr, nRows, activeCols, dim) {
  const out = new Float32Array(nRows * dim);
  for (let r = 0; r < nRows; r += 1) {
    const oBase = r * dim;
    for (let c = 0; c < activeCols; c += 1) {
      const cBase = (r * activeCols + c) * dim;
      for (let d = 0; d < dim; d += 1) {
        out[oBase + d] = f32(out[oBase + d] + arr[cBase + d]);
      }
    }
  }
  return out;
}

function reduceCellsMax(arr, nRows, activeCols, dim, includeZero) {
  const out = new Float32Array(nRows * dim);
  for (let r = 0; r < nRows; r += 1) {
    const oBase = r * dim;
    const firstOff = r * activeCols * dim;
    for (let d = 0; d < dim; d += 1) {
      let best = arr[firstOff + d];
      if (includeZero && best < 0) best = 0;
      for (let c = 1; c < activeCols; c += 1) {
        const v = arr[(r * activeCols + c) * dim + d];
        if (v > best) best = v;
      }
      out[oBase + d] = best;
    }
  }
  return out;
}

function execByteConvPrefix(
  block,
  mod,
  gridFull,
  numLines,
  gridFullCols,
  regs,
  numRegs,
  cellBus
) {
  const params = mod.params;
  const cBlk = block.grid_cols !== undefined ? block.grid_cols : mod.manifest.grid_cols;
  const outOffset = block.out_offset || 0;
  const outDim = block.out_dim || 0;
  const residual = Boolean(block.residual);
  const maskPad = block.mask_pad !== undefined ? Boolean(block.mask_pad) : true;
  const cellOutName = block.cell_out || null;

  if (numLines === 0) {
    if (cellOutName) {
      const dCell = inferCellDim(block, params);
      cellBus[cellOutName] = { data: new Float32Array(0), cols: cBlk, dim: dCell };
    }
    return;
  }

  const grid = sliceGridCols(gridFull, numLines, gridFullCols, cBlk);
  const rowLens = computeRowLens(grid, numLines, cBlk);
  const nonblank = [];
  let maxCol = 0;
  for (let r = 0; r < numLines; r += 1) {
    if (rowLens[r] > 0) {
      nonblank.push(r);
      if (rowLens[r] > maxCol) maxCol = rowLens[r];
    }
  }

  const tokEmb = params[block.tok_emb];
  const vocabSize = tokEmb.rows;
  const dE = tokEmb.cols;
  const colEmb = block.col_emb ? params[block.col_emb] : null;

  if (maskPad && nonblank.length === 0) {
    const dCell = inferCellDim(block, params);
    if (cellOutName) {
      cellBus[cellOutName] = {
        data: new Float32Array(numLines * cBlk * dCell),
        cols: cBlk,
        dim: dCell,
      };
    }
    if (outDim > 0) {
      const zeroRow = computeZeroBcpPoolRow(block, params, dCell);
      const pooled = fillRowsFromTemplate(zeroRow, numLines);
      const feat = finishBcpLineMlp(block, params, pooled, numLines);
      writeRegs(regs, numLines, numRegs, outOffset, outDim, feat, residual);
    }
    return;
  }

  const nRows = maskPad ? nonblank.length : numLines;
  const activeCols = maskPad ? maxCol : cBlk;
  const totalCells = nRows * activeCols;
  const valid = maskPad ? new Uint8Array(totalCells) : null;

  const h = new Float32Array(totalCells * dE);
  const tokData = tokEmb.data;
  const colData = colEmb ? colEmb.data : null;

  for (let rIdx = 0; rIdx < nRows; rIdx += 1) {
    const origRow = maskPad ? nonblank[rIdx] : rIdx;
    const gRowOff = origRow * cBlk;
    for (let c = 0; c < activeCols; c += 1) {
      const cell = rIdx * activeCols + c;
      const b = grid[gRowOff + c];
      if (valid) {
        if (b === 0) continue;
        valid[cell] = 1;
      }
      const code = vocabSize < 256 && b >= vocabSize ? vocabSize - 1 : b;
      const tOff = code * dE;
      const hOff = cell * dE;
      if (colData) {
        const cOff = c * dE;
        for (let d = 0; d < dE; d += 1) {
          h[hOff + d] = f32(tokData[tOff + d] + colData[cOff + d]);
        }
      } else {
        for (let d = 0; d < dE; d += 1) {
          h[hOff + d] = tokData[tOff + d];
        }
      }
    }
  }

  let x1 = h;
  let dX1 = dE;
  if (block.pre_conv_w) {
    const preW = params[block.pre_conv_w];
    const preB = block.pre_conv_b ? params[block.pre_conv_b] : null;
    const p = conv1dCols(h, nRows, activeCols, preW, preB, Boolean(block.pre_conv_causal));
    applyActInPlace(p, block.pre_conv_act || "relu");
    if (valid) maskCellsInPlace(p, valid, totalCells, preW.outCh);
    const cat = concatLast([h, p], [dE, preW.outCh], totalCells);
    x1 = cat.data;
    dX1 = cat.dim;
  }

  let c1 = null;
  let dC1 = 0;
  if (block.pref1_w) {
    const excl = block.pref1_exclusive !== undefined ? Boolean(block.pref1_exclusive) : true;
    const pref = colPrefix(x1, nRows, activeCols, params[block.pref1_w], excl, valid);
    c1 = pref.data;
    dC1 = pref.dim;
  }

  let g1 = null;
  let dG1 = 0;
  if (block.gate1_w) {
    const g1W = params[block.gate1_w];
    const g1B = block.gate1_b ? params[block.gate1_b] : null;
    dG1 = g1W.cols;
    const gateIn = c1 ? concatLast([x1, c1], [dX1, dC1], totalCells).data : x1;
    g1 = linearActAndMask(gateIn, totalCells, g1W, g1B, block.gate1_act || "relu", valid);
  }

  let c2 = null;
  let dC2 = 0;
  if (block.pref2_w) {
    const excl = block.pref2_exclusive !== undefined ? Boolean(block.pref2_exclusive) : false;
    const pref = colPrefix(g1 || x1, nRows, activeCols, params[block.pref2_w], excl, valid);
    c2 = pref.data;
    dC2 = pref.dim;
  }

  let cells;
  let dCell;
  if (block.fuse_w) {
    const fW = params[block.fuse_w];
    const fB = block.fuse_b ? params[block.fuse_b] : null;
    dCell = fW.cols;
    const fArrs = [x1];
    const fDims = [dX1];
    if (g1) {
      fArrs.push(g1);
      fDims.push(dG1);
    }
    if (c2) {
      fArrs.push(c2);
      fDims.push(dC2);
    }
    const fuseIn = fArrs.length > 1 ? concatLast(fArrs, fDims, totalCells).data : x1;
    cells = linearActAndMask(fuseIn, totalCells, fW, fB, block.fuse_act || "relu", valid);
  } else if (g1) {
    cells = g1;
    dCell = dG1;
  } else {
    cells = x1;
    dCell = dX1;
  }

  if (cellOutName) {
    if (maskPad) {
      const fullCells = new Float32Array(numLines * cBlk * dCell);
      const rowStride = activeCols * dCell;
      for (let rIdx = 0; rIdx < nRows; rIdx += 1) {
        const origRow = nonblank[rIdx];
        fullCells.set(
          cells.subarray(rIdx * rowStride, (rIdx + 1) * rowStride),
          origRow * cBlk * dCell
        );
      }
      cellBus[cellOutName] = { data: fullCells, cols: cBlk, dim: dCell };
    } else {
      cellBus[cellOutName] = { data: cells, cols: cBlk, dim: dCell };
    }
  }

  if (outDim <= 0) return;

  const hasPadZero = maskPad && activeCols < cBlk;
  const subParts = [];
  const subDims = [];

  if (block.col_sum_w) {
    const w = params[block.col_sum_w];
    const b = block.col_sum_b ? params[block.col_sum_b] : null;
    const sums = reduceCellsSum(cells, nRows, activeCols, dCell);
    const s = matmulRows(sums, nRows, w, b);
    applyActInPlace(s, block.col_sum_act || "linear");
    subParts.push(s);
    subDims.push(w.cols);
  }

  if (block.col_max_w) {
    const w = params[block.col_max_w];
    const b = block.col_max_b ? params[block.col_max_b] : null;
    const maxs = reduceCellsMax(cells, nRows, activeCols, dCell, hasPadZero);
    const m = matmulRows(maxs, nRows, w, b);
    applyActInPlace(m, block.col_max_act || "linear");
    subParts.push(m);
    subDims.push(w.cols);
  }

  for (const bank of block.conv_banks || []) {
    const poolKind = bank.pool || "sum";
    if (!VALID_BANK_POOLS.has(poolKind)) {
      throw new Error(`Unknown conv_bank pool: ${poolKind}`);
    }
    const bw = params[bank.w];
    const bb = bank.b ? params[bank.b] : null;
    const bo = conv1dCols(cells, nRows, activeCols, bw, bb, Boolean(bank.causal));
    applyActInPlace(bo, bank.act || "relu");
    const bDim = bw.outCh;
    if (valid) maskCellsInPlace(bo, valid, totalCells, bDim);

    const bp =
      poolKind === "max"
        ? reduceCellsMax(bo, nRows, activeCols, bDim, hasPadZero)
        : reduceCellsSum(bo, nRows, activeCols, bDim);
    subParts.push(bp);
    subDims.push(bDim);
  }

  let subFeat;
  let poolDim;
  if (subParts.length === 0) {
    subFeat = reduceCellsSum(cells, nRows, activeCols, dCell);
    poolDim = dCell;
  } else if (subParts.length === 1) {
    subFeat = subParts[0];
    poolDim = subDims[0];
  } else {
    const cat = concatLast(subParts, subDims, nRows);
    subFeat = cat.data;
    poolDim = cat.dim;
  }

  let pooled;
  if (maskPad && nRows < numLines) {
    const zeroRow = computeZeroBcpPoolRow(block, params, dCell);
    pooled = fillRowsFromTemplate(zeroRow, numLines);
    for (let rIdx = 0; rIdx < nRows; rIdx += 1) {
      const origRow = nonblank[rIdx];
      pooled.set(
        subFeat.subarray(rIdx * poolDim, (rIdx + 1) * poolDim),
        origRow * poolDim
      );
    }
  } else {
    pooled = subFeat;
  }

  const feat = finishBcpLineMlp(block, params, pooled, numLines);
  writeRegs(regs, numLines, numRegs, outOffset, outDim, feat, residual);
}

// ---------------------------------------------------------------------------
// Block Primitive 2: sparse_assoc
// ---------------------------------------------------------------------------

function binarySearchUint32(arr, target) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = arr[mid];
    if (v === target) return mid;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

function computeActiveCellMask(block, grid, numLines, cBlk, cellBus) {
  const active = new Uint8Array(numLines * cBlk);
  const maskBusName = block.mask_bus || null;
  if (!maskBusName) {
    for (let i = 0; i < active.length; i += 1) {
      if (grid[i] !== 0) active[i] = 1;
    }
    return active;
  }

  const bus = cellBus[maskBusName];
  const busData = bus.data;
  const busCols = bus.cols;
  if (busCols < cBlk) {
    throw new Error(
      `mask_bus '${maskBusName}' width (${busCols}) is smaller than block grid_cols (${cBlk})`
    );
  }
  const busDim = bus.dim;
  const ch = block.mask_channel || 0;
  const thr = f32(block.mask_threshold !== undefined ? block.mask_threshold : 0.5);
  const inv = Boolean(block.mask_invert);

  for (let r = 0; r < numLines; r += 1) {
    const gRow = r * cBlk;
    const bRow = r * busCols;
    for (let c = 0; c < cBlk; c += 1) {
      if (grid[gRow + c] === 0) continue;
      const val = busData[(bRow + c) * busDim + ch];
      if (inv ? val <= thr : val > thr) {
        active[gRow + c] = 1;
      }
    }
  }
  return active;
}

function extractLineTokenHashes(grid, active, lut, rowOff, cBlk, maxTokLen) {
  const lineHashes = [];
  let c = 0;
  while (c < cBlk) {
    const u = active[rowOff + c] ? lut[grid[rowOff + c]] : 0;
    if (u === 0) {
      c += 1;
      continue;
    }
    let h = FNV_OFFSET;
    let len = 0;
    while (c < cBlk) {
      const ub = active[rowOff + c] ? lut[grid[rowOff + c]] : 0;
      if (ub === 0) break;
      if (len < maxTokLen) {
        h = Math.imul((h ^ ub) >>> 0, FNV_PRIME) >>> 0;
        len += 1;
      }
      c += 1;
    }
    lineHashes.push(h);
  }
  return lineHashes;
}

function lookupSparseTable(table, qLines, qKeys, numLines, reduceMode) {
  const outDim = table.outDim;
  const out = new Float32Array(numLines * outDim);
  const keys = table.keys;
  if (keys.length === 0 || qKeys.length === 0) return out;

  const indptr = table.indptr;
  const cols = table.cols;
  const vals = table.vals;
  const scale = table.scale;
  const scaleSingle = scale.length === 1;

  for (let i = 0; i < qKeys.length; i += 1) {
    const row = binarySearchUint32(keys, qKeys[i]);
    if (row < 0) continue;
    const base = qLines[i] * outDim;
    const s0 = indptr[row];
    const s1 = indptr[row + 1];
    if (reduceMode === "max") {
      for (let e = s0; e < s1; e += 1) {
        const c = cols[e];
        const sc = scaleSingle ? scale[0] : scale[c];
        const v = f32(vals[e] * sc);
        if (v > out[base + c]) out[base + c] = v;
      }
    } else {
      for (let e = s0; e < s1; e += 1) {
        const c = cols[e];
        const sc = scaleSingle ? scale[0] : scale[c];
        out[base + c] = f32(out[base + c] + f32(vals[e] * sc));
      }
    }
  }

  if (reduceMode === "clamp01") {
    for (let i = 0; i < out.length; i += 1) {
      const v = out[i];
      out[i] = v <= 0 ? 0 : v >= 1 ? 1 : v;
    }
  }
  return out;
}

function accumulateSimhash(qLines, qKeys, numLines, simhashDim) {
  const out = new Float32Array(numLines * simhashDim);
  if (qKeys.length === 0 || numLines === 0) return out;

  const k1 = Math.min(simhashDim, 32);
  for (let i = 0; i < qKeys.length; i += 1) {
    const h1 = qKeys[i] >>> 0;
    const h2 = Math.imul((h1 ^ SIMHASH_MIX_XOR) >>> 0, SIMHASH_MIX_MUL) >>> 0;
    const base = qLines[i] * simhashDim;
    for (let k = 0; k < k1; k += 1) {
      out[base + k] = f32(out[base + k] + (((h1 >>> k) & 1) !== 0 ? 1.0 : -1.0));
    }
    for (let k = 32; k < simhashDim; k += 1) {
      out[base + k] = f32(out[base + k] + (((h2 >>> (k - 32)) & 1) !== 0 ? 1.0 : -1.0));
    }
  }
  l2NormSliceInPlace(out, numLines, simhashDim, 0, simhashDim);
  return out;
}

function writeHashOutputs(block, mod, qLines, qKeys, numLines, regs, numRegs) {
  const params = mod.params;
  const outOffset = block.out_offset || 0;
  const outDim = block.out_dim;
  const residual = Boolean(block.residual);
  const reduceMode = block.reduce || "sum";
  if (!VALID_REDUCES.has(reduceMode)) {
    throw new Error(`Unknown sparse_assoc reduce mode: ${reduceMode}`);
  }
  const simhashDim = block.simhash_dim || 0;
  if (simhashDim < 0 || simhashDim > MAX_SIMHASH_DIM) {
    throw new Error(`simhash_dim must be in 0..${MAX_SIMHASH_DIM}, got ${simhashDim}`);
  }

  const parts = [];
  const dims = [];
  if (block.table) {
    const tbl = mod.sparseTables[block.table];
    const tblOut = lookupSparseTable(tbl, qLines, qKeys, numLines, reduceMode);
    if (block.out_b) {
      const b = params[block.out_b].data;
      for (let r = 0; r < numLines; r += 1) {
        const off = r * tbl.outDim;
        for (let d = 0; d < tbl.outDim; d += 1) {
          tblOut[off + d] = f32(tblOut[off + d] + b[d]);
        }
      }
    }
    applyActInPlace(tblOut, block.out_act || "linear");
    parts.push(tblOut);
    dims.push(tbl.outDim);
  }
  if (simhashDim > 0) {
    parts.push(accumulateSimhash(qLines, qKeys, numLines, simhashDim));
    dims.push(simhashDim);
  }

  let y;
  if (parts.length === 1) {
    y = parts[0];
  } else if (parts.length > 1) {
    y = concatLast(parts, dims, numLines).data;
  } else {
    y = new Float32Array(numLines * outDim);
  }
  writeRegs(regs, numLines, numRegs, outOffset, outDim, y, residual);
}

function execFeatureAssoc(block, params, numLines, regs, numRegs) {
  const inOffset = block.in_offset || 0;
  const outOffset = block.out_offset || 0;
  const x = readRegsSlice(regs, numLines, numRegs, inOffset, block.in_dim);
  let h = x;
  if (block.key_w) {
    h = matmulRows(x, numLines, params[block.key_w], block.key_b ? params[block.key_b] : null);
    applyActInPlace(h, block.key_act || "relu");
  }
  let y = h;
  if (block.val_w) {
    y = matmulRows(h, numLines, params[block.val_w], block.val_b ? params[block.val_b] : null);
    applyActInPlace(y, block.out_act || "linear");
  }
  if (block.gate_w) {
    const g = matmulRows(
      x,
      numLines,
      params[block.gate_w],
      block.gate_b ? params[block.gate_b] : null
    );
    applyActInPlace(g, block.gate_act || "clamp01");
    for (let i = 0; i < y.length; i += 1) {
      y[i] = f32(y[i] * g[i]);
    }
  }
  writeRegs(regs, numLines, numRegs, outOffset, block.out_dim, y, Boolean(block.residual));
}

function appendLineTokenNgrams(r, lineHashes, has1, has2, has3, skipWin, qLines, qKeys) {
  const m = lineHashes.length;
  if (has1) {
    for (let i = 0; i < m; i += 1) {
      qLines.push(r);
      qKeys.push(lineHashes[i]);
    }
  }
  if (has2) {
    for (let i = 0; i + 1 < m; i += 1) {
      qLines.push(r);
      qKeys.push(hashCombine(lineHashes[i], lineHashes[i + 1]));
    }
  }
  if (has3) {
    for (let i = 0; i + 2 < m; i += 1) {
      qLines.push(r);
      qKeys.push(hashCombine(hashCombine(lineHashes[i], lineHashes[i + 1]), lineHashes[i + 2]));
    }
  }
  for (let gap = 1; gap <= skipWin; gap += 1) {
    for (let i = 0; i + gap < m; i += 1) {
      qLines.push(r);
      qKeys.push(hashSkipBigramIds(lineHashes[i], lineHashes[i + gap]));
    }
  }
}

function execTokenHash(block, mod, grid, active, numLines, cBlk, regs, numRegs) {
  const lut = mod.luts[block.lut];
  const maxTokLen = block.max_tok_len || 64;
  const ngramOrders = block.ngram_orders || [1];
  let has1 = false;
  let has2 = false;
  let has3 = false;
  for (let oi = 0; oi < ngramOrders.length; oi += 1) {
    if (ngramOrders[oi] === 1) has1 = true;
    else if (ngramOrders[oi] === 2) has2 = true;
    else if (ngramOrders[oi] === 3) has3 = true;
  }
  const skipWin = block.skip_bigram_window || 0;
  const qLines = [];
  const qKeys = [];

  for (let r = 0; r < numLines; r += 1) {
    const lineHashes = extractLineTokenHashes(grid, active, lut, r * cBlk, cBlk, maxTokLen);
    appendLineTokenNgrams(r, lineHashes, has1, has2, has3, skipWin, qLines, qKeys);
  }
  writeHashOutputs(block, mod, qLines, qKeys, numLines, regs, numRegs);
}

function hashByteWindow(uGrid, validMask, startPos, w, reqContig) {
  if (validMask[startPos] === 0) return -1;
  let h = FNV_OFFSET;
  for (let step = 0; step < w; step += 1) {
    if (reqContig && step > 0 && validMask[startPos + step] === 0) return -1;
    h = Math.imul((h ^ uGrid[startPos + step]) >>> 0, FNV_PRIME) >>> 0;
  }
  return h;
}

function execByteNgram(block, mod, grid, active, numLines, cBlk, regs, numRegs) {
  const lut = block.lut ? mod.luts[block.lut] : null;
  const ngramLens = block.ngram_lens || [3];
  const reqContig =
    block.require_contiguous !== undefined ? Boolean(block.require_contiguous) : true;

  const uGrid = new Uint8Array(numLines * cBlk);
  const validMask = new Uint8Array(numLines * cBlk);
  for (let i = 0; i < uGrid.length; i += 1) {
    if (active[i] === 0) continue;
    const v = lut ? lut[grid[i]] : grid[i];
    uGrid[i] = v;
    if (!lut || v !== 0) validMask[i] = 1;
  }

  const qLines = [];
  const qKeys = [];
  for (let wIdx = 0; wIdx < ngramLens.length; wIdx += 1) {
    const w = ngramLens[wIdx];
    if (w <= 0 || w > cBlk) continue;
    const span = cBlk - w + 1;
    for (let r = 0; r < numLines; r += 1) {
      const rowOff = r * cBlk;
      for (let c = 0; c < span; c += 1) {
        const h = hashByteWindow(uGrid, validMask, rowOff + c, w, reqContig);
        if (h >= 0) {
          qLines.push(r);
          qKeys.push(h);
        }
      }
    }
  }
  writeHashOutputs(block, mod, qLines, qKeys, numLines, regs, numRegs);
}

function selectLineKeys(lineHashes, select, numKeys, numBuckets) {
  const cnt = lineHashes.length;
  const chosen = [];
  if (select === "last") {
    const startK = Math.max(0, cnt - numKeys);
    for (let idx = startK; idx < cnt; idx += 1) {
      chosen.push((lineHashes[idx] % numBuckets) + 1);
    }
    return chosen;
  }
  if (select === "unique_first") {
    const seen = new Set();
    for (let idx = 0; idx < cnt; idx += 1) {
      const bk = (lineHashes[idx] % numBuckets) + 1;
      if (seen.has(bk)) continue;
      seen.add(bk);
      chosen.push(bk);
      if (chosen.length >= numKeys) break;
    }
    return chosen;
  }
  const lim = Math.min(cnt, numKeys);
  for (let idx = 0; idx < lim; idx += 1) {
    chosen.push((lineHashes[idx] % numBuckets) + 1);
  }
  return chosen;
}

function matchesAnyRefKey(chosen, regs, rBase, cmpDim) {
  for (let k = 0; k < chosen.length; k += 1) {
    const bf = f32(chosen[k]);
    for (let ri = 0; ri < cmpDim; ri += 1) {
      const rv = regs[rBase + ri];
      if (rv > 0.5 && Math.abs(bf - rv) < 0.5) return 1;
    }
  }
  return 0;
}

function execKeyHash(block, mod, grid, active, numLines, cBlk, regs, numRegs) {
  const lut = mod.luts[block.lut];
  const maxTokLen = block.max_tok_len || 64;
  const numKeys = block.num_keys || 1;
  const numBuckets = block.num_buckets !== undefined ? block.num_buckets : 65536;
  if (numBuckets < 1 || numBuckets > MAX_KEY_BUCKETS) {
    throw new Error(`num_buckets must be in 1..${MAX_KEY_BUCKETS}, got ${numBuckets}`);
  }
  const select = block.select || "first";
  if (!VALID_SELECTS.has(select)) {
    throw new Error(`Unknown key_hash select mode: ${select}`);
  }
  const emitCount = Boolean(block.emit_count);
  const hasCmp = block.compare_in_offset !== undefined && block.compare_in_dim !== undefined;
  const cmpOff = block.compare_in_offset || 0;
  const cmpDim = block.compare_in_dim || 0;
  const outDim = block.out_dim;

  const out = new Float32Array(numLines * outDim);
  for (let r = 0; r < numLines; r += 1) {
    const lineHashes = extractLineTokenHashes(grid, active, lut, r * cBlk, cBlk, maxTokLen);
    if (lineHashes.length === 0) continue;

    const chosen = selectLineKeys(lineHashes, select, numKeys, numBuckets);
    const oBase = r * outDim;
    for (let k = 0; k < chosen.length; k += 1) {
      out[oBase + k] = f32(chosen[k]);
    }

    let cursor = numKeys;
    if (emitCount) {
      out[oBase + cursor] = f32(lineHashes.length);
      cursor += 1;
    }
    if (hasCmp) {
      out[oBase + cursor] =
        chosen.length > 0 && cmpDim > 0
          ? matchesAnyRefKey(chosen, regs, r * numRegs + cmpOff, cmpDim)
          : 0;
    }
  }
  writeRegs(regs, numLines, numRegs, block.out_offset || 0, outDim, out, Boolean(block.residual));
}

function execSparseAssoc(block, mod, gridFull, numLines, gridFullCols, regs, numRegs, cellBus) {
  if (numLines === 0) return;

  const mode = block.mode;
  if (mode === "feature_assoc") {
    execFeatureAssoc(block, mod.params, numLines, regs, numRegs);
    return;
  }

  const cBlk = block.grid_cols !== undefined ? block.grid_cols : mod.manifest.grid_cols;
  const grid = sliceGridCols(gridFull, numLines, gridFullCols, cBlk);
  const active = computeActiveCellMask(block, grid, numLines, cBlk, cellBus);

  if (mode === "token_hash") {
    execTokenHash(block, mod, grid, active, numLines, cBlk, regs, numRegs);
    return;
  }
  if (mode === "byte_ngram") {
    execByteNgram(block, mod, grid, active, numLines, cBlk, regs, numRegs);
    return;
  }
  if (mode === "key_hash") {
    execKeyHash(block, mod, grid, active, numLines, cBlk, regs, numRegs);
    return;
  }
  throw new Error(`Unknown sparse_assoc mode: ${mode}`);
}

// ---------------------------------------------------------------------------
// Block Primitive 3: looped_state
// ---------------------------------------------------------------------------

function computeSlotFeatLen(slotDim, readKeyRegs, readReduce, slotSummary) {
  let len = 0;
  if (readKeyRegs.length > 0) {
    len += readReduce === "concat" ? readKeyRegs.length * slotDim : slotDim;
  }
  len += slotSummary.length * slotDim;
  return len;
}

function readSlotKeysInto(slotMem, numSlots, slotDim, regs, xBase, readKeyRegs, readReduce, dst) {
  if (readReduce === "concat") {
    let off = 0;
    for (let i = 0; i < readKeyRegs.length; i += 1) {
      const k = Math.floor(regs[xBase + readKeyRegs[i]] + 0.5);
      const sBase = k > 0 ? ((k - 1) % numSlots) * slotDim : -1;
      for (let d = 0; d < slotDim; d += 1) {
        dst[off + d] = sBase >= 0 ? slotMem[sBase + d] : 0;
      }
      off += slotDim;
    }
    return off;
  }

  for (let d = 0; d < slotDim; d += 1) dst[d] = 0;
  let first = true;
  for (let i = 0; i < readKeyRegs.length; i += 1) {
    const k = Math.floor(regs[xBase + readKeyRegs[i]] + 0.5);
    if (k <= 0) continue;
    const sBase = ((k - 1) % numSlots) * slotDim;
    if (readReduce === "sum") {
      for (let d = 0; d < slotDim; d += 1) dst[d] = f32(dst[d] + slotMem[sBase + d]);
    } else if (first) {
      for (let d = 0; d < slotDim; d += 1) dst[d] = slotMem[sBase + d];
      first = false;
    } else {
      for (let d = 0; d < slotDim; d += 1) {
        if (slotMem[sBase + d] > dst[d]) dst[d] = slotMem[sBase + d];
      }
    }
  }
  return slotDim;
}

function readSlotFeaturesInto(
  slotMem,
  numSlots,
  slotDim,
  regs,
  xBase,
  readKeyRegs,
  readReduce,
  slotSummary,
  dst
) {
  let off =
    readKeyRegs.length > 0
      ? readSlotKeysInto(slotMem, numSlots, slotDim, regs, xBase, readKeyRegs, readReduce, dst)
      : 0;

  for (let st = 0; st < slotSummary.length; st += 1) {
    const stat = slotSummary[st];
    if (stat === "sum") {
      for (let d = 0; d < slotDim; d += 1) {
        let acc = 0;
        for (let s = 0; s < numSlots; s += 1) {
          acc = f32(acc + slotMem[s * slotDim + d]);
        }
        dst[off + d] = acc;
      }
    } else if (stat === "max") {
      for (let d = 0; d < slotDim; d += 1) {
        let best = slotMem[d];
        for (let s = 1; s < numSlots; s += 1) {
          const v = slotMem[s * slotDim + d];
          if (v > best) best = v;
        }
        dst[off + d] = best;
      }
    } else if (stat === "nonzero_count") {
      for (let d = 0; d < slotDim; d += 1) {
        let cnt = 0;
        for (let s = 0; s < numSlots; s += 1) {
          if (slotMem[s * slotDim + d] > 0.5) cnt += 1;
        }
        dst[off + d] = f32(cnt);
      }
    } else {
      throw new Error(`Unknown slot_summary stat: ${stat}`);
    }
    off += slotDim;
  }
}

function updateSlotMemStep(cfg, slotMem, hVec, regs, xBase) {
  const { numSlots, slotDim, writeKeyRegs, slotMode, hasSlotMin, hasSlotMax, slotMin, slotMax } = cfg;

  if (cfg.skW) {
    matvecSparse(hVec, 0, cfg.skW, cfg.skB, cfg.skBuf);
    applyActInPlace(cfg.skBuf, cfg.skAct);
    const skSingle = cfg.skBuf.length === 1;
    for (let s = 0; s < numSlots; s += 1) {
      const sBase = s * slotDim;
      for (let d = 0; d < slotDim; d += 1) {
        slotMem[sBase + d] = f32(
          slotMem[sBase + d] * (skSingle ? cfg.skBuf[0] : cfg.skBuf[d])
        );
      }
    }
  }

  if (writeKeyRegs.length === 0 || !cfg.svW) return;

  matvecSparse(hVec, 0, cfg.svW, cfg.svB, cfg.svBuf);
  applyActInPlace(cfg.svBuf, cfg.svAct);
  if (cfg.sgW) {
    matvecSparse(hVec, 0, cfg.sgW, cfg.sgB, cfg.sgBuf);
    applyActInPlace(cfg.sgBuf, cfg.sgAct);
  }
  const sgSingle = !cfg.sgBuf || cfg.sgBuf.length === 1;

  for (let wi = 0; wi < writeKeyRegs.length; wi += 1) {
    const k = Math.floor(regs[xBase + writeKeyRegs[wi]] + 0.5);
    if (k <= 0) continue;
    const sBase = ((k - 1) % numSlots) * slotDim;
    for (let d = 0; d < slotDim; d += 1) {
      const g = cfg.sgBuf ? (sgSingle ? cfg.sgBuf[0] : cfg.sgBuf[d]) : 1.0;
      const gv = f32(g * cfg.svBuf[d]);
      let nv;
      if (slotMode === "max") {
        nv = gv > slotMem[sBase + d] ? gv : slotMem[sBase + d];
      } else if (slotMode === "overwrite") {
        nv = f32(f32(slotMem[sBase + d] * f32(1.0 - g)) + gv);
      } else {
        nv = f32(slotMem[sBase + d] + gv);
      }
      if (hasSlotMin && nv < slotMin) nv = slotMin;
      if (hasSlotMax && nv > slotMax) nv = slotMax;
      slotMem[sBase + d] = nv;
    }
  }
}

function execLoopedState(block, mod, numLines, regs, numRegs) {
  if (numLines === 0) return;

  const params = mod.params;
  const inOffset = block.in_offset || 0;
  const inDim = block.in_dim;
  const outOffset = block.out_offset || 0;
  const outDim = block.out_dim;
  const residual = Boolean(block.residual);
  const stateDim = block.state_dim || 0;
  const direction = block.direction || "forward";
  if (!VALID_DIRECTIONS.has(direction)) {
    throw new Error(`Unknown looped_state direction: ${direction}`);
  }
  const numPasses = block.num_passes || 1;
  if (numPasses < 1 || numPasses > MAX_LOOP_PASSES) {
    throw new Error(`num_passes must be in 1..${MAX_LOOP_PASSES}, got ${numPasses}`);
  }
  const carry = Boolean(block.carry_state_across_passes);

  const initState = block.init_state
    ? Float32Array.from(params[block.init_state].data)
    : new Float32Array(stateDim);
  const hasStateMin = block.state_min !== undefined && block.state_min !== null;
  const hasStateMax = block.state_max !== undefined && block.state_max !== null;
  const stateMin = hasStateMin ? f32(block.state_min) : 0;
  const stateMax = hasStateMax ? f32(block.state_max) : 0;

  const hW = block.h_w ? params[block.h_w] : null;
  const hB = block.h_b ? params[block.h_b] : null;
  const hAct = block.h_act || "relu";

  const keepW = block.keep_w ? params[block.keep_w] : null;
  const keepB = block.keep_b ? params[block.keep_b] : null;
  const keepAct = block.keep_act || "clamp01";

  const updW = block.upd_w ? params[block.upd_w] : null;
  const updB = block.upd_b ? params[block.upd_b] : null;
  const updAct = block.upd_act || "linear";

  const outW = block.out_w ? params[block.out_w] : null;
  const outB = block.out_b ? params[block.out_b] : null;
  const outAct = block.out_act || "linear";

  const rawSlots = block.slots || null;
  const hasSlots = Boolean(rawSlots && rawSlots.num_slots > 0);
  if (hasSlots) {
    const rr = rawSlots.read_reduce || "max";
    if (!VALID_READ_REDUCES.has(rr)) {
      throw new Error(`Unknown slot read_reduce: ${rr}`);
    }
    const sm = rawSlots.slot_mode || "accumulate";
    if (!VALID_SLOT_MODES.has(sm)) {
      throw new Error(`Unknown slot_mode: ${sm}`);
    }
  }
  const slotCfg = hasSlots
    ? {
        numSlots: rawSlots.num_slots,
        slotDim: rawSlots.slot_dim,
        readKeyRegs: rawSlots.read_key_regs || [],
        readReduce: rawSlots.read_reduce || "max",
        slotSummary: rawSlots.slot_summary || ["sum", "max"],
        writeKeyRegs: rawSlots.write_key_regs || [],
        slotMode: rawSlots.slot_mode || "accumulate",
        hasSlotMin: rawSlots.slot_min !== undefined && rawSlots.slot_min !== null,
        hasSlotMax: rawSlots.slot_max !== undefined && rawSlots.slot_max !== null,
        slotMin: rawSlots.slot_min !== undefined && rawSlots.slot_min !== null ? f32(rawSlots.slot_min) : 0,
        slotMax: rawSlots.slot_max !== undefined && rawSlots.slot_max !== null ? f32(rawSlots.slot_max) : 0,
        skW: rawSlots.slot_keep_w ? params[rawSlots.slot_keep_w] : null,
        skB: rawSlots.slot_keep_b ? params[rawSlots.slot_keep_b] : null,
        skAct: rawSlots.slot_keep_act || "clamp01",
        skBuf: rawSlots.slot_keep_w ? new Float32Array(params[rawSlots.slot_keep_w].cols) : null,
        svW: rawSlots.slot_val_w ? params[rawSlots.slot_val_w] : null,
        svB: rawSlots.slot_val_b ? params[rawSlots.slot_val_b] : null,
        svAct: rawSlots.slot_val_act || "relu",
        svBuf: rawSlots.slot_val_w ? new Float32Array(params[rawSlots.slot_val_w].cols) : null,
        sgW: rawSlots.slot_gate_w ? params[rawSlots.slot_gate_w] : null,
        sgB: rawSlots.slot_gate_b ? params[rawSlots.slot_gate_b] : null,
        sgAct: rawSlots.slot_gate_act || "clamp01",
        sgBuf: rawSlots.slot_gate_w ? new Float32Array(params[rawSlots.slot_gate_w].cols) : null,
      }
    : null;

  const mDim = slotCfg
    ? computeSlotFeatLen(
        slotCfg.slotDim,
        slotCfg.readKeyRegs,
        slotCfg.readReduce,
        slotCfg.slotSummary
      )
    : 0;
  const outSources = block.out_sources || (hasSlots ? ["state", "m_post"] : ["state"]);

  const cellInDim = inDim + stateDim + mDim;
  const hDim = hW ? hW.cols : cellInDim;

  const state = Float32Array.from(initState);
  const slotMem = slotCfg ? new Float32Array(slotCfg.numSlots * slotCfg.slotDim) : null;
  const mPrev = new Float32Array(mDim);
  const mPost = new Float32Array(mDim);
  const cellIn = new Float32Array(cellInDim);
  const hBuf = new Float32Array(hDim);
  const keepBuf = keepW ? new Float32Array(keepW.cols) : null;
  const updBuf = updW ? new Float32Array(updW.cols) : null;

  const srcDims = { x: inDim, state: stateDim, m_prev: mDim, m_post: mDim, h: hDim };
  let outInDim = 0;
  for (const src of outSources) {
    if (!(src in srcDims)) throw new Error(`Unknown out_source: ${src}`);
    outInDim += srcDims[src];
  }
  const outIn = new Float32Array(outInDim);
  const yBuf = new Float32Array(outDim);
  const passOut = new Float32Array(numLines * outDim);

  for (let pIdx = 0; pIdx < numPasses; pIdx += 1) {
    if (pIdx > 0 && !carry) {
      state.set(initState);
      if (slotMem) slotMem.fill(0);
    }

    for (let step = 0; step < numLines; step += 1) {
      const t = direction === "forward" ? step : numLines - 1 - step;
      const xBase = t * numRegs + inOffset;

      if (slotCfg && slotMem) {
        readSlotFeaturesInto(
          slotMem,
          slotCfg.numSlots,
          slotCfg.slotDim,
          regs,
          xBase,
          slotCfg.readKeyRegs,
          slotCfg.readReduce,
          slotCfg.slotSummary,
          mPrev
        );
      }

      let ci = 0;
      for (let d = 0; d < inDim; d += 1) cellIn[ci++] = regs[xBase + d];
      for (let d = 0; d < stateDim; d += 1) cellIn[ci++] = state[d];
      for (let d = 0; d < mDim; d += 1) cellIn[ci++] = mPrev[d];

      let hVec;
      if (hW) {
        matvecSparse(cellIn, 0, hW, hB, hBuf);
        applyActInPlace(hBuf, hAct);
        hVec = hBuf;
      } else {
        hVec = cellIn;
      }

      if (slotCfg && slotMem) {
        updateSlotMemStep(slotCfg, slotMem, hVec, regs, xBase);
        readSlotFeaturesInto(
          slotMem,
          slotCfg.numSlots,
          slotCfg.slotDim,
          regs,
          xBase,
          slotCfg.readKeyRegs,
          slotCfg.readReduce,
          slotCfg.slotSummary,
          mPost
        );
      }

      if (stateDim > 0) {
        if (keepW) {
          matvecSparse(hVec, 0, keepW, keepB, keepBuf);
          applyActInPlace(keepBuf, keepAct);
        }
        if (updW) {
          matvecSparse(hVec, 0, updW, updB, updBuf);
          applyActInPlace(updBuf, updAct);
        }
        const kSingle = !keepBuf || keepBuf.length === 1;
        const uSingle = !updBuf || updBuf.length === 1;
        for (let d = 0; d < stateDim; d += 1) {
          const gk = keepBuf ? (kSingle ? keepBuf[0] : keepBuf[d]) : 1.0;
          const ut = updBuf ? (uSingle ? updBuf[0] : updBuf[d]) : 0.0;
          let ns = f32(f32(gk * state[d]) + ut);
          if (hasStateMin && ns < stateMin) ns = stateMin;
          if (hasStateMax && ns > stateMax) ns = stateMax;
          state[d] = ns;
        }
      }

      const srcMap = {
        x: regs.subarray(xBase, xBase + inDim),
        state,
        m_prev: mPrev,
        m_post: mPost,
        h: hVec,
      };
      let oi = 0;
      for (let si = 0; si < outSources.length; si += 1) {
        const vec = srcMap[outSources[si]];
        outIn.set(vec, oi);
        oi += vec.length;
      }

      const pBase = t * outDim;
      if (outW) {
        matvecSparse(outIn, 0, outW, outB, yBuf);
        applyActInPlace(yBuf, outAct);
        passOut.set(yBuf, pBase);
      } else {
        passOut.set(outIn, pBase);
      }
    }

    writeRegs(regs, numLines, numRegs, outOffset, outDim, passOut, residual);
  }
}

// ---------------------------------------------------------------------------
// Block Primitive 4: banded_attn_readout
// ---------------------------------------------------------------------------

function qkDot(qFlat, qBase, kFlat, kBase, headDim) {
  let dot = 0;
  for (let d = 0; d < headDim; d += 1) {
    dot = f32(dot + f32(qFlat[qBase + d] * kFlat[kBase + d]));
  }
  return dot;
}

function execBandedAttention(block, params, numLines, regs, numRegs, inOffset, inDim, outOffset, outDim, residual) {
  const x = readRegsSlice(regs, numLines, numRegs, inOffset, inDim);
  const numHeads = block.num_heads;
  const radius = block.radius !== undefined ? block.radius : 16;
  const win = 2 * radius + 1;

  const wv = params[block.wv];
  const wo = params[block.wo];
  const bRel = params[block.b_rel].data;
  const bSink = params[block.b_sink].data;
  const valDim = wv.cols / numHeads;

  const vFlat = matmulRows(x, numLines, wv, null);
  const hasQk = Boolean(block.wq && block.wk);
  let qFlat = null;
  let kFlat = null;
  let headDim = 0;
  if (hasQk) {
    const wq = params[block.wq];
    const wk = params[block.wk];
    headDim = wq.cols / numHeads;
    const invScale = f32(1.0 / Math.sqrt(headDim));
    qFlat = matmulRows(x, numLines, wq, null);
    for (let i = 0; i < qFlat.length; i += 1) qFlat[i] = f32(qFlat[i] * invScale);
    kFlat = matmulRows(x, numLines, wk, null);
  }

  const activeOffsetsByHead = [];
  for (let h = 0; h < numHeads; h += 1) {
    const offs = [];
    const relBase = h * win;
    for (let off = -radius; off <= radius; off += 1) {
      if (bRel[relBase + off + radius] > -1000.0) {
        offs.push(off);
      }
    }
    activeOffsetsByHead.push(offs);
  }

  const merged = new Float32Array(numLines * numHeads * valDim);
  const logits = new Float32Array(win + 1);
  const weights = new Float32Array(win + 1);

  for (let h = 0; h < numHeads; h += 1) {
    const offs = activeOffsetsByHead[h];
    const relBase = h * win;
    const sinkLogit = bSink[h];
    const hValStride = numHeads * valDim;
    const hValOff = h * valDim;
    const hQkStride = numHeads * headDim;
    const hQkOff = h * headDim;

    for (let i = 0; i < numLines; i += 1) {
      let maxLogit = sinkLogit;
      const validSlots = [];
      const validJs = [];

      for (let oi = 0; oi < offs.length; oi += 1) {
        const off = offs[oi];
        const j = i + off;
        if (j < 0 || j >= numLines) continue;
        const slot = off + radius;
        let lg = bRel[relBase + slot];
        if (hasQk) {
          lg = f32(lg + qkDot(qFlat, i * hQkStride + hQkOff, kFlat, j * hQkStride + hQkOff, headDim));
        }
        logits[slot] = lg;
        if (lg > maxLogit) maxLogit = lg;
        validSlots.push(slot);
        validJs.push(j);
      }

      let sumExp = f32(Math.exp(f32(sinkLogit - maxLogit)));
      for (let vi = 0; vi < validSlots.length; vi += 1) {
        const slot = validSlots[vi];
        const w = f32(Math.exp(f32(logits[slot] - maxLogit)));
        weights[slot] = w;
        sumExp = f32(sumExp + w);
      }

      const outBase = i * hValStride + hValOff;
      for (let vi = 0; vi < validSlots.length; vi += 1) {
        const slot = validSlots[vi];
        const j = validJs[vi];
        const prob = f32(weights[slot] / sumExp);
        const vBase = j * hValStride + hValOff;
        for (let d = 0; d < valDim; d += 1) {
          merged[outBase + d] = f32(merged[outBase + d] + f32(prob * vFlat[vBase + d]));
        }
      }
    }
  }

  const attnB = block.attn_b ? params[block.attn_b] : null;
  const attnOut = matmulRows(merged, numLines, wo, attnB);
  if (outDim > 0) {
    writeRegs(regs, numLines, numRegs, outOffset, outDim, attnOut, residual);
  }

  if (block.ffn1_w && outDim > 0) {
    const zFfn = readRegsSlice(regs, numLines, numRegs, outOffset, outDim);
    const fh = matmulRows(
      zFfn,
      numLines,
      params[block.ffn1_w],
      block.ffn1_b ? params[block.ffn1_b] : null
    );
    applyActInPlace(fh, block.ffn1_act || "relu");
    let fo = fh;
    if (block.ffn2_w) {
      fo = matmulRows(
        fh,
        numLines,
        params[block.ffn2_w],
        block.ffn2_b ? params[block.ffn2_b] : null
      );
      applyActInPlace(fo, block.ffn2_act || "linear");
    }
    const ffnRes = block.ffn_residual !== undefined ? Boolean(block.ffn_residual) : true;
    writeRegs(regs, numLines, numRegs, outOffset, outDim, fo, ffnRes);
  }
}

function execDocHead(dh, params, zRo, lpMat, nHeads, numLines, roDim) {
  const poolMode = dh.pool_mode || "mean_max";
  if (!VALID_POOL_MODES.has(poolMode)) {
    throw new Error(`Unknown doc_head pool_mode: ${poolMode}`);
  }
  let docVec;

  if (poolMode === "line_probs_mlp") {
    if (!lpMat) throw new Error(`doc_head '${dh.name}' uses line_probs_mlp without line_w`);
    docVec = new Float32Array(nHeads * 2);
    if (numLines > 0) {
      for (let h = 0; h < nHeads; h += 1) {
        let mx = lpMat[h];
        let sm = 0;
        for (let r = 0; r < numLines; r += 1) {
          const v = lpMat[r * nHeads + h];
          if (v > mx) mx = v;
          sm = f32(sm + v);
        }
        docVec[h] = mx;
        docVec[nHeads + h] = f32(sm / numLines);
      }
    }
  } else {
    const priorLines = f32(dh.prior_lines !== undefined ? dh.prior_lines : 1.0);
    docVec = new Float32Array(roDim * 2);
    if (numLines > 0) {
      let gate;
      if (dh.pool_gate_w) {
        gate = matmulRows(
          zRo,
          numLines,
          params[dh.pool_gate_w],
          dh.pool_gate_b ? params[dh.pool_gate_b] : null
        );
        applyActInPlace(gate, "sigmoid");
      } else {
        gate = new Float32Array(numLines);
        gate.fill(1.0);
      }
      let gSum = 0;
      for (let r = 0; r < numLines; r += 1) gSum = f32(gSum + gate[r]);
      const denom = f32(gSum + priorLines);

      for (let d = 0; d < roDim; d += 1) {
        let sumV = 0;
        let maxV = 0;
        for (let r = 0; r < numLines; r += 1) {
          const zv = zRo[r * roDim + d];
          const gv = gate[r];
          sumV = f32(sumV + f32(zv * gv));
          const rv = zv > 0 ? f32(zv * gv) : 0;
          if (rv > maxV) maxV = rv;
        }
        docVec[d] = f32(sumV / denom);
        docVec[roDim + d] = maxV;
      }
    }
  }

  let hVec = docVec;
  if (dh.doc1_w) {
    hVec = matmulRows(hVec, 1, params[dh.doc1_w], dh.doc1_b ? params[dh.doc1_b] : null);
    applyActInPlace(hVec, dh.doc1_act || "relu");
  }
  let outV;
  if (dh.doc2_w) {
    outV = matmulRows(hVec, 1, params[dh.doc2_w], dh.doc2_b ? params[dh.doc2_b] : null);
    applyActInPlace(outV, dh.doc2_act || "sigmoid");
  } else {
    outV = Float32Array.from(hVec);
    applyActInPlace(outV, dh.doc2_act || "sigmoid");
  }
  return outV[0];
}

function execBandedAttnReadout(block, mod, numLines, regs, numRegs, lineProbsOut, scoresOut) {
  const params = mod.params;
  const inOffset = block.in_offset || 0;
  const inDim = block.in_dim || 0;
  const outOffset = block.out_offset !== undefined ? block.out_offset : inOffset;
  const outDim = block.out_dim || 0;
  const residual = Boolean(block.residual);

  if (block.wv && numLines > 0) {
    execBandedAttention(
      block,
      params,
      numLines,
      regs,
      numRegs,
      inOffset,
      inDim,
      outOffset,
      outDim,
      residual
    );
  }

  const hasAttnOut = Boolean(block.wv && outDim > 0);
  const roOff =
    block.readout_in_offset !== undefined
      ? block.readout_in_offset
      : hasAttnOut
        ? outOffset
        : inOffset;
  const roDim =
    block.readout_in_dim !== undefined
      ? block.readout_in_dim
      : hasAttnOut
        ? outDim
        : inDim;
  const zRo = roDim > 0 ? readRegsSlice(regs, numLines, numRegs, roOff, roDim) : new Float32Array(0);

  let lpMat = null;
  let nHeads = 0;
  if (block.line_w) {
    const headNames = block.head_names;
    nHeads = headNames.length;
    if (numLines === 0) {
      lpMat = new Float32Array(0);
    } else {
      lpMat = matmulRows(
        zRo,
        numLines,
        params[block.line_w],
        block.line_b ? params[block.line_b] : null
      );
      applyActInPlace(lpMat, block.line_act || "sigmoid");
    }

    const docPool = block.doc_pool || "max";
    if (!VALID_DOC_POOLS.has(docPool)) {
      throw new Error(`Unknown doc_pool: ${docPool}`);
    }
    const topk = block.topk || 3;
    for (let h = 0; h < nHeads; h += 1) {
      const col = new Float32Array(numLines);
      for (let r = 0; r < numLines; r += 1) {
        col[r] = lpMat[r * nHeads + h];
      }
      const hName = headNames[h];
      lineProbsOut[hName] = col;
      if (numLines === 0) {
        scoresOut[hName] = 0.0;
      } else if (docPool === "mean") {
        let sum = 0;
        for (let r = 0; r < numLines; r += 1) sum = f32(sum + col[r]);
        scoresOut[hName] = f32(sum / numLines);
      } else if (docPool === "topk_mean") {
        const sorted = Float32Array.from(col).sort();
        const kEff = Math.min(numLines, topk);
        let sum = 0;
        for (let r = numLines - kEff; r < numLines; r += 1) sum = f32(sum + sorted[r]);
        scoresOut[hName] = f32(sum / kEff);
      } else {
        let best = col[0];
        for (let r = 1; r < numLines; r += 1) {
          if (col[r] > best) best = col[r];
        }
        scoresOut[hName] = best;
      }
    }
  }

  for (const dh of block.doc_heads || []) {
    scoresOut[dh.name] = execDocHead(dh, params, zRo, lpMat, nHeads, numLines, roDim);
  }
}

// ---------------------------------------------------------------------------
// Pure Forward Execution Entrypoints
// ---------------------------------------------------------------------------

export function runGrid(mod, grid, numLines, cols) {
  const manifest = mod.manifest;
  const numRegs = manifest.num_regs;
  const regs = new Float32Array(numLines * numRegs);
  const cellBus = {};
  const lineProbs = {};
  const scores = {};

  const dispatch = {
    byte_conv_prefix: (blk) =>
      execByteConvPrefix(blk, mod, grid, numLines, cols, regs, numRegs, cellBus),
    sparse_assoc: (blk) =>
      execSparseAssoc(blk, mod, grid, numLines, cols, regs, numRegs, cellBus),
    looped_state: (blk) => execLoopedState(blk, mod, numLines, regs, numRegs),
    banded_attn_readout: (blk) =>
      execBandedAttnReadout(blk, mod, numLines, regs, numRegs, lineProbs, scores),
  };

  for (const block of manifest.blocks) {
    const fn = dispatch[block.type];
    if (!fn) throw new Error(`Unsupported block type: ${block.type}`);
    fn(block);
  }

  const modulesView = {};
  for (const mi of manifest.modules || []) {
    const mName = mi.name;
    const heads = mi.heads || [];
    const localHeads = mi.local_heads || heads;
    const docScores = mi.doc_scores || [];
    const localDocScores = mi.local_doc_scores || docScores;

    const mScores = {};
    const mLp = {};
    for (let i = 0; i < heads.length; i += 1) {
      if (heads[i] in scores) mScores[localHeads[i]] = scores[heads[i]];
      if (heads[i] in lineProbs) mLp[localHeads[i]] = lineProbs[heads[i]];
    }
    for (let i = 0; i < docScores.length; i += 1) {
      if (docScores[i] in scores) mScores[localDocScores[i]] = scores[docScores[i]];
    }
    modulesView[mName] = { scores: mScores, line_probs: mLp };
  }

  return { scores, line_probs: lineProbs, modules: modulesView, num_lines: numLines };
}

export function run(mod, textOrGrid) {
  if (textOrGrid && typeof textOrGrid === "object" && textOrGrid.grid instanceof Uint8Array) {
    return runGrid(mod, textOrGrid.grid, textOrGrid.numLines, textOrGrid.cols);
  }
  const manifest = mod.manifest;
  const cols = manifest.grid_cols !== undefined ? manifest.grid_cols : DEFAULT_GRID_COLS;
  const tabWidth = manifest.tab_width !== undefined ? manifest.tab_width : DEFAULT_TAB_WIDTH;
  const enc = encodeByteGrid(textOrGrid, cols, tabWidth);
  return runGrid(mod, enc.grid, enc.numLines, enc.cols);
}

// ---------------------------------------------------------------------------
// Optional Node.js CLI (Never Touched in Browsers)
// ---------------------------------------------------------------------------

const CLI_USAGE =
  "Usage: node wsp.mjs <model.wsp> [--inspect | --batch | --bench N [input] | [input]]\n";

const CLI_HELP =
  `${CLI_USAGE}\n` +
  "Options:\n" +
  "  --inspect         Print model metadata as JSON without running it.\n" +
  '  --batch           Read one JSON object per line ({"text": "..."} or {"grid": [[...]]}) from stdin.\n' +
  "  --bench N [file]  Run N warm iterations on a file (or stdin) and report avg_latency_ms.\n" +
  "  -h, --help        Show this help message and exit.\n";

function parsePositiveInt(raw) {
  if (typeof raw !== "string" || raw.length === 0) return -1;
  let val = 0;
  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i);
    if (code < 48 || code > 57) return -1;
    val = val * 10 + (code - 48);
  }
  return val >= 1 && Number.isSafeInteger(val) ? val : -1;
}

function serializeResult(res) {
  const lp = {};
  for (const [k, arr] of Object.entries(res.line_probs)) {
    lp[k] = Array.from(arr);
  }
  return {
    num_lines: res.num_lines,
    scores: res.scores,
    line_probs: lp,
  };
}

function runGridPayload(mod, gridRows) {
  const rows = gridRows.length;
  const fallbackCols = mod.manifest.grid_cols || DEFAULT_GRID_COLS;
  const cols = rows > 0 ? gridRows[0].length : fallbackCols;
  const flat = new Uint8Array(rows * cols);
  for (let r = 0; r < rows; r += 1) {
    flat.set(gridRows[r], r * cols);
  }
  return runGrid(mod, flat, rows, cols);
}

function runBatchCli(mod, fs) {
  const lines = fs.readFileSync(0, "utf-8").split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const ln = lines[i].trim();
    if (!ln) continue;
    const payload = JSON.parse(ln);
    const t0 = performance.now();
    const res =
      payload.grid !== undefined
        ? runGridPayload(mod, payload.grid)
        : run(mod, payload.text);
    const out = serializeResult(res);
    out.latency_ms = performance.now() - t0;
    process.stdout.write(`${JSON.stringify(out)}\n`);
  }
}

async function runCli(argv, fs) {
  if (
    argv[2] === "--help" ||
    argv[2] === "-h" ||
    argv[3] === "--help" ||
    argv[3] === "-h"
  ) {
    process.stdout.write(CLI_HELP);
    process.exit(0);
  }
  if (argv.length < 3) {
    process.stderr.write(CLI_USAGE);
    process.exit(2);
  }

  const mod = await loadWsp(argv[2]);

  if (argv[3] === "--inspect") {
    process.stdout.write(`${JSON.stringify(inspectWsp(mod), null, 2)}\n`);
    return;
  }

  if (argv[3] === "--batch") {
    runBatchCli(mod, fs);
    return;
  }

  if (argv[3] === "--bench") {
    const iters = argv.length >= 5 ? parsePositiveInt(argv[4]) : -1;
    if (iters < 1) {
      process.stderr.write(`Invalid --bench iteration count.\n${CLI_USAGE}`);
      process.exit(2);
    }
    const text =
      argv.length >= 6 ? fs.readFileSync(argv[5], "utf-8") : fs.readFileSync(0, "utf-8");
    emitTimedRun(mod, text, iters, "avg_latency_ms");
    return;
  }

  const text = argv.length >= 4 ? fs.readFileSync(argv[3], "utf-8") : fs.readFileSync(0, "utf-8");
  emitTimedRun(mod, text, 1, "latency_ms");
}

function emitTimedRun(mod, text, iters, metricKey) {
  if (iters > 1) {
    for (let i = 0; i < 5; i += 1) run(mod, text);
  }
  const t0 = performance.now();
  let res = null;
  for (let i = 0; i < iters; i += 1) {
    res = run(mod, text);
  }
  const out = serializeResult(res);
  out[metricKey] = (performance.now() - t0) / iters;
  process.stdout.write(`${JSON.stringify(out)}\n`);
}

async function maybeRunCli() {
  if (!IS_NODE || !process.argv || !process.argv[1]) return;
  const fs = await loadNodeModule("fs");
  const { pathToFileURL } = await loadNodeModule("url");
  if (
    fs.existsSync(process.argv[1]) &&
    import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href
  ) {
    await runCli(process.argv, fs);
  }
}

maybeRunCli().catch((err) => {
  if (IS_NODE && process.stderr) {
    process.stderr.write(`${err && err.stack ? err.stack : String(err)}\n`);
    process.exit(1);
  }
  throw err;
});
