# Changelog

## v0.8.0 (2026-12-02)

### Added
- Optional behavioral pack (`--pack behavioral`, `7.57 KiB`) that catches tangled variables, mid-loop cursor edits, and functions mixing too many phases.
- Support for custom or linked `.wsp` weight packs (`--weights team.wsp`) via bundled `microwsp` Python and JS runtimes with zero cross-pack interference.
- CLI support for `.mts`, `.cts`, `.hh`, `.hxx`, and `.bash` source files.
- Automatic update-check opt-out when `PRE_COMMIT` is set.

### Fixed
- Skipped non-code files (Markdown, HCL, CSS) passed by name or glob (#14, #15, #18).
- Stopped `dense_line` from flagging one-line Go method declarations (#13).
- Stopped `comment_echo` from flagging Python PEP 723 `# /// script` metadata headers (#17).
- Stopped `duplicate_block` from flagging Go `interface` method lists and Bash path arrays (#12).
- Preserved non-breaking spaces (`U+00A0`) and raw tabs (`\t`) in the encoder instead of turning them into normal characters.
- Closed 19-space and 21-to-23-space indent-shrink loopholes in `deep_nesting`.
- Closed ragged odd-indent control-header and `#elif` loopholes in `cramped_layout`.
- Closed trailing backslash (`\`) before blank lines on its own channel so modulo `%` lines stay clean.
- Calibrated the behavioral pack to fix the CPython `gzip.py` false alarm and cut stdlib flags from 46% to 12%.
- Refactored loop and state helpers in `grid_target.py`, `wsp.py`, and `wsp.mjs` so the entire repo passes both core and behavioral checks cleanly.

### Known limits
- Behavioral checks rely on a fixed keyword table and are not zero-vocabulary like the core model.
- Behavioral checks slow down linearly on large files and work best on changed diffs or CI.
- Bugs, type errors, security issues, lines past 128 columns, and no-space `#comment` lines stay out of scope.
