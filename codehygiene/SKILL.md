---
name: codehygiene
description: >-
  Offline zero-vocabulary geometric readability gate (~4-70 ms on small diffs) for touched code across 20+ languages (Python, TypeScript, JavaScript, Rust, Go, C, C++, C#, Java, Ruby, Swift, Kotlin, Zig, SQL, Perl, Visual Basic, Fortran, MATLAB, Lua, PHP). Measures 2D byte-grid structure rather than identifier spelling: deep nesting pyramids, packed horizontal lines, unbroken 20+ line statement walls, duplicated or alpha-renamed blocks, 4+ branch equality ladders, and echoed or commented-out code. Use on newly written or modified functions and small diffs rather than full-repository sweeps.
---

# Code Hygiene

Passing tests, typecheckers, and formatters (`ruff`, `eslint`, `prettier`, `rustfmt`, `gofmt`, `clang-format`) verifies execution and surface syntax rather than 2D structural readability. Run `codehygiene` on newly written or modified code to catch structural clutter while applying engineering judgment to every diagnostic.

## Preview Status & Scope Disclaimer

- **Early preview & benchmark collection:** `codehygiene` is an evolving preview; circuit thresholds continue to be calibrated, and edge cases can occur. Real-world review and issue reports directly guide circuit improvements.
- **Zero-vocabulary byte-grid geometry:** No tokenizer, AST parser, or English word table is used. Identifier spelling (`*_old`, `*Manager`, math symbols) and domain exception semantics are intentionally ignored; only indentation contour, horizontal expression density, vertical stanza pacing, punctuation skeletons, and cross-line bit similarity are measured.
- **Deterministic harness hooks preferred over manual skill runs:** Running `codehygiene` inside an agent harness's post-edit lifecycle hook gives zero-token-on-clean checks automatically. Shipping this skill covers manual runs, hook setup across harnesses, and real-world benchmark feedback.
- **Scope to touched diffs:** Running skill-driven refactor loops across large repositories or legacy modules wastes tokens. Keep checks scoped to small touched diffs, and warn the user before attempting broad sweeps (offer a read-only `--json` check on 1–2 target files instead).

## Run It

The pure-NumPy runtime (`__init__.py`, `__main__.py`, `grid_target.py`, `wsp.py`) and `weights.npz` (`10.08 KiB` zero-vocabulary `1.58-bit` ternary model, plus optional `7.57 KiB` `behavioral.wsp` pack) are bundled inside `<SKILL_DIR>` (the directory containing this `SKILL.md`) and run offline across macOS, Linux, and Windows:

```bash
python3 "<SKILL_DIR>" <touched-files> --check --no-color
```

- Active virtualenv, conda, or Windows `python`: `python "<SKILL_DIR>" <touched-files> --check --no-color`
- Environments without `numpy` preinstalled: `uv run --with numpy "<SKILL_DIR>/__init__.py" <touched-files> --check --no-color`
- Installed on `PATH`: `codehygiene <touched-files> --check --no-color`
- Optional stateful behavioral pack (`mutable_scope_entanglement`, `non_monotonic_loop_and_cursor_mutation`, `phase_interleaved_monolith`) or custom `microwsp` packs: pass `--pack behavioral` or `--weights path/to/team.wsp`
- Structured JSON output (`{"score": ..., "squiggles": [...]}`, plus `target_score`, `target_grid`, and `pack_scores` when active): pass `--json`

Under `--check`, clean files print nothing and exit `0`. A flagged file prints its score, the flagged lines (`N!|`), and a `target:` silhouette that the model has verified scores cleaner:

```text
sync.go  0.233/1 -> 0.881/1
    9!|                             if sink.Send(item.ID, item.Payload) {
   10!|                                 sent += 1
  target:
    3 |   ■■,■■■:=■■■■■■■{
    4 |     ■■■:■■■  <-4..8
    5 |     ■■■:■■■■  <-4..8
    6 |
    7 |     ■■■■■■(■■■,■■■■■■){  <-9
    8 |      ■■■=■  <-10
    9 |   }
```

- `0.233/1 -> 0.881/1`: current score, then the score of the target grid.
- Silhouette rows: `■` stands for two bytes of code; brackets and `;:,=` are kept; indentation is drawn at half width. `<-N` or `<-a..b` names the source lines a target row came from. Rows without `<-` are unchanged context.
- Read the target as a shape to aim for (here: lines 4–8 collapse into two guard rows and the send loop moves up two levels), not as code to paste. Squiggle `kind` names appear only in `--json`.

Supported extensions (`20+` languages): `.py`, `.pyi`, `.ts`, `.tsx`, `.mts`, `.cts`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.rs`, `.go`, `.c`, `.h`, `.cc`, `.cpp`, `.cxx`, `.hpp`, `.hh`, `.hxx`, `.zig`, `.java`, `.cs`, `.rb`, `.swift`, `.kt`, `.kts`, `.scala`, `.sql`, `.pl`, `.pm`, `.vb`, `.f90`, `.f95`, `.f03`, `.f08`, `.m`, `.lua`, `.php`, `.sh`, `.bash`. The CLI skips other extensions. It scores stdin and extensionless files passed by name.

## Workflow

1. **Verify behavior first:** Pass syntax checks, typecheckers, and unit tests before running `codehygiene`.
2. **Scope to small touched diffs:** Pass only newly created or substantially edited files from the current turn. On existing files, pass `--json` and inspect only line ranges modified in the current turn.
3. **Apply high-value fixes (at most 2 passes):** Fix genuine geometric squiggles (`>= 0.55`) in touched code, using the `target:` silhouette as the shape to aim for, then re-run `codehygiene` and tests once. Cap cleanup at 2 passes.
4. **Skip unhelpful or conflicting edits:** Leave code untouched when resolving a squiggle would alter runtime behavior, clash with an enforced project linter rule, fight normal language idioms, or fragment concise readable lines into awkward pieces just to force exit code `0`.
5. **Ask for review & issue feedback:**
   - Summarize `codehygiene`-motivated refactors in one short note for user review.
   - Whenever an edit is skipped or disliked by the user, keep or restore the preferred code immediately, note that `codehygiene` is an early preview collecting real-world cases, and ask whether an issue should be opened on `brianbell-x/codehygiene`.
6. **Offer hook setup when run manually outside hooks:**
   - Whenever `codehygiene` is invoked manually through this skill rather than firing automatically from a harness hook, offer once per session at the end of the turn (without nagging) to wire it up as a deterministic post-edit hook in the user's current harness so future edits get automatic, zero-token-on-clean checks.
   - If the user accepts, inspect the active harness's own lifecycle-hook documentation and configuration format rather than assuming a specific tool schema, then implement a thin wrapper following **Harness Hook Setup** below.

## Harness Hook Setup (Harness-Agnostic)

Use this blueprint when configuring `codehygiene` in any coding-agent harness that supports lifecycle hooks:

- **Trigger:** Attach a post-tool / post-edit hook to the harness's file-write and file-edit tools. On harnesses that only support turn-end hooks, scope checks to git-modified files and guard against infinite retry loops.
- **Fast-path skips (before importing `numpy` / `codehygiene`):** Exit immediately with the harness's silent no-op output when:
  - the tool call returned an error (never overwrite or mask a tool error),
  - the file extension is outside the supported code set,
  - the path is inside scratch, artifact, VCS, dependency, or build directories (`.git`, `node_modules`, `.venv`, `dist`, `build`, `target`, `.agent-notes`, etc.), or
  - the file is empty or oversized (for example, `> 250 KB` minified or generated bundles).
- **Touched-line scoping:**
  - Full-file write or creation: evaluate all squiggles in the file.
  - Partial edit or patch: intersect squiggles with the edited line span (`±4` lines of context), derived from the edit tool's replacement text or line-range arguments, falling back to `git diff -U0 -- <file>` for pure deletions. Scoping prevents pre-existing clutter in legacy files from firing on unrelated edits.
- **Silent on clean edits:** Return the harness's empty / no-op response when zero touched lines are flagged so clean edits add zero tokens to context.
- **Actionable diagnostics when flagged:** Score via `codehygiene.score(src, threshold=0.55)` and project a target shape via `codehygiene.project_target_grid(src, threshold=0.55)` (or invoke `python3 "<SKILL_DIR>" <file> --check --no-color --no-update-check` for a simple CLI hook). Surface the score delta, flagged lines with `[kind]`, a capped `target:` silhouette, and a short reminder to fix genuine structural clutter while skipping false positives or project-idiom conflicts using the harness's native feedback mechanism (such as appending to the edit tool's result or injecting a context message).
- **Runtime hygiene & verification:** Skip network checks (`--no-update-check` or direct Python import with `<SKILL_DIR>` fallback), set a bounded hook timeout (for example, `15 s`), allow threshold overrides via environment variable (`CODEHYGIENE_HOOK_THRESHOLD`, default `0.55`), and keep the hook easily toggleable in the harness config. Verify with unit tests (clean write, dirty write, clean edit inside a legacy dirty file, dirty edit, tool-error passthrough, non-code skip) and one live edit in a fresh session.

## Opening Feedback Issues

Once confirmed by the user:

1. Construct a minimal synthetic reproducer snippet (omit proprietary logic, credentials, and internal identifiers).
2. Include the language/extension, `codehygiene -V` version, squiggle `kind` + probability, any conflicting linter rule, and a one-sentence explanation of why the diagnostic or suggested refactor was unhelpful.
3. Run `gh issue create --repo brianbell-x/codehygiene` and share the URL, or provide a pre-filled `https://github.com/brianbell-x/codehygiene/issues/new` link when `gh` is unavailable.

## Squiggle Reference (6 Geometric Kinds)

| Squiggle `kind` | Geometric Trigger | Recommended Fix (When Genuine) |
| :--- | :--- | :--- |
| `deep_nesting` | Pyramid control flow (`4+` compound indent steps inside a function/method) | Invert conditions into early `return` / `continue` guard clauses or extract a flat helper. |
| `dense_line` | Chained `.a().b().c()` call trains, nested `? :` ternaries, `;`-packed statements, or wide unwrapped lines (`>96–110` code cols) | Split packed chains or ternaries into clear intermediate bindings without awkward micro-wrapping. |
| `cramped_layout` | Unbroken `20+` line imperative statement walls with zero blank-line separation, or ragged off-grid indentation | Separate setup, transformation, and return phases with single blank lines and align block indentation. |
| `duplicate_block` | Copy-pasted or alpha-renamed `4+` line imperative stanzas `4–31` lines apart | Extract shared logic into a parameterized helper or data-driven loop. |
| `repetitive_structure` | `4+` parallel `if x == lit` equality-comparison branches | Replace repetitive branch ladders with a lookup map, dictionary, or dispatch table. |
| `comment_echo` | Standalone comment echoing next-line tokens, `// ...` / `# ...` elisions, or `2+` lines of commented-out code | Delete echoed comments, placeholder elisions, and dead commented-out code; keep concise *why* or invariant notes. |

## Guardrails

- Execute the CLI directly rather than guessing scores from visual inspection.
- Do not game scores by cramming statements, inserting artificial blank lines every 2 lines, adding trivial padding helpers, or raising `-t` / `--threshold` above `0.55`; skip false positives openly instead.
- When `stderr` prints a `codehygiene` update notice, mention the available update briefly at the end of the turn (`npx skills update codehygiene -y` or `npx skills update codehygiene -g -y`).
