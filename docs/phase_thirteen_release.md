# Phase 13 research paper and repository release

Phase 13 converts the frozen Phase 11 evidence into publication artifacts. It does
not simulate paths, evaluate policies, alter checkpoints, or access a new stress
suite. Phase 12 extensions remain excluded.

## Deliverables

- Final outcome-led `README.md` with badges, commands, evidence map, architecture, and
  claim boundary.
- Formal `paper/main.tex` report following the required ten-section outline, with
  bibliography, architecture, research figures, eight core tables, appendices, and
  release provenance.
- Deterministically generated `docs/architecture.svg`,
  `docs/final_result_tables.md`, and LaTeX figure/table inputs.
- Cross-phase `docs/validation_summary.md` and explicit `docs/limitations.md`.
- Evidence-qualified `docs/cv_bullets.md`.
- `robust-hedging build-report` and `make paper`, which verify the immutable final
  artifact hashes before generating report inputs.
- Report regression tests for deterministic output, table count, context disclosure,
  and refusal of changed frozen metrics.

## Release checks

The final release requires all tests, Ruff, mypy, the CPU smoke reproduction, a clean
LaTeX build, text extraction, and visual inspection of every PDF page. The release tag
is `v1.0.0`.
