# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Personal skills** from [jejagents](https://github.com/jejjohnson/jejagents), when installed in `~/.claude/skills/`, set the house style: `python-style` for any Python, `eman-style-math` for any maths, `code-sketch` for pseudocode, `eman-prose-tech` for prose in the maintainer's voice, `report` and then `gh-issue` to file an issue. Where a skill and the rules here disagree, the rules win.
- **Subagents** (`.claude/agents/`), both read-only, both used by `tracerax-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in `docs/api/capabilities.md`, a shared private helper, or a function functax or integrix already has?
  - `correctness-reviewer`: the Lagrangian reviewer: sign of the backward wind, the clock a wind is sampled on, reused keys, dropped particles, mass at walls, dtype, gradients, doctest accuracy, test tolerances.
- **Test runs.** `uv run poe test` is the unit tier; `uv run poe test-extended` runs the slow and integration tiers ("Test tiers" in `.claude/rules/tests.md`).
- **GitHub.** GraphQL is blocked in Claude sessions, so issues, sub-issue and blocked-by links go through REST (`gh api repos/...`, as `gh-issue`, `link-gh-issues` and `.github/scripts/link-issues.sh` do). When the `gh` CLI is unavailable, use the GitHub MCP tools for the same operations (PRs, issues, review threads, check runs).
- **Commits.** No `Co-Authored-By: Claude` trailer and no "Generated with Claude Code" line, unless the maintainer asks.
