# Delivery pipeline

Every task in `docs/todo.md` passes through six roles. Each writes one handoff file in `.pipeline/<TaskId>/`. This follows the BMAD method: the PRD and architecture are the source of truth, and each task is a story with acceptance checks.

| Step | Agent | Writes | Edits code? |
|---|---|---|---|
| 1 | planner | `1-plan.md`: requirement, acceptance checks, risks | No |
| 2 | architect | `2-design.md`: functions, signatures, data flow, test plan | No |
| 3 | developer | `3-dev-notes.md` + production code in `src/` | Yes, `src/` only |
| 4 | tester (SQA) | `4-test-report.md` + tests in `tests/` | Yes, `tests/` only |
| 5 | code-reviewer | `5-review.md`: APPROVE or CHANGES_REQUESTED | No |
| 6 | designer | `6-figures.md` + figures in `docs/figures/` (only for tasks that produce figures) | `plots.py` only |

If the review says CHANGES_REQUESTED, the work goes back to the developer, then the tester, then the reviewer again.

**Commands** (run from the repo root):
- Tests: `uv run pytest -q`
- Lint (optional): `uv run python -m pyflakes src tests`
- Full sweep: `uv run python -m particle_tracking.sweep`

**Rules for every agent:**
- Read `CLAUDE.md`, `docs/prd.md` and `docs/architecture.md` first.
- Analysis modules never read ground truth (NFR2).
- No commits, pushes or resets. The author commits after each approved task.
- No AI attribution lines in commits or files.
