---
description: Fetch and summarize upstream activity for a list of tracked third-party repos, diffed against each one's local checkout, to decide whether pulling an upstream bump is worth it. Use for a periodic upstream-drift check.
allowed-tools: Read, Edit, Bash
---

Fetch each tracked upstream repo's latest activity, compare it against the local checkout HEAD, and emit a per-repo summary that says whether a bump is worth pulling.

**Runs**: `git fetch` per repo + `gh api` for GitHub-hosted PRs/issues.
**Output**: One summary block per repo (Update Summary / Relevance / Recommended action items).
**Use when**: Periodic upstream-drift check, or before work that depends on one of the tracked repos.

## Scope

The monitor list, per-repo metadata (remote, tracked branch, host, kind), reconciliation rule, and relevance lens all live in [reference.md](reference.md). Unless the user names a specific repo, date, or commit range, analyze exactly the reference list, always diffed against the **current local checkout HEAD** — never a previous run's state. Re-running with no new upstream activity yields the same output every time.

## Steps

1. **Reconcile the monitor list** per the rule in [reference.md](reference.md) (some entries may be auto-discoverable from a manifest; others are maintained by hand). Report any row auto-added; never auto-remove a row without confirming with the user.

2. **For each repo**, from its local path:
   ```bash
   LOCAL_HEAD=$(git rev-parse HEAD)
   git fetch origin <tracked-branch> --quiet
   REMOTE_HEAD=$(git rev-parse origin/<tracked-branch>)
   git log --oneline "$LOCAL_HEAD..$REMOTE_HEAD"
   ```
   If `LOCAL_HEAD` == `REMOTE_HEAD`, still emit the block, stating "up to date" (0 commits, 0 merged PRs).

3. **GitHub-hosted repos** — enrich with open PRs and open issues:
   ```bash
   GIT_CONFIG_NOSYSTEM=1 gh api "repos/<owner>/<repo>/pulls?state=open&sort=updated&direction=desc&per_page=10" \
     --jq '.[] | {number, title, url, updated_at, head: .head.ref}'
   GIT_CONFIG_NOSYSTEM=1 gh api "repos/<owner>/<repo>/issues?state=open&sort=updated&direction=desc&per_page=10" \
     --jq '.[] | select(.pull_request == null) | {number, title, url, updated_at}'
   ```
   Merged PRs come from grepping the step-2 commit subjects for the `(#<number>)` squash-merge suffix — no extra API call.

4. **Non-GitHub repos** — skip `gh api` (it only talks to GitHub). Use the step-2 commit log only and note the host lacks PR/issue enrichment.

5. **Emit one block per repo**, exactly:

   ```markdown
   # <repo name>

   ## Update Summary
   <local short sha> → <remote short sha> on `<tracked-branch>`, <N> new commits (or "up to date").
   - Merged PRs: <list, or "none">
   - Addressed issues: <list, or "none">
   - New branches being developed: <brief, or "none noted">
   - PRs pending: <brief, or "none">
   - Issues pending: <brief, or "none">
   - Other notable items: <brief, or omit>

   ## Relevance to current project
   <1-3 sentences, judged by the per-repo relevance lens in reference.md. Say "no relevant changes" plainly when that's the case — don't pad.>

   ## Recommended action items
   <Bump the local pin? Follow the Recommendation policy below. Cite the specific commit(s)/PR(s), and name the exact commit to move to — normally the remote HEAD this run examined.>
   ```

6. Present all blocks together.

## Recommendation policy

The diff is always against local HEAD and the skill keeps no "last run" state — so **the git pin is the persisted record of what's been reviewed**. A reviewed commit only stops reappearing on the next run once the pin advances past it. So default toward recommending a bump, not toward holding:

- **Relevant change** (touches a consumed API / intrinsic, or the bit-exact integer-math reference — per the relevance lens) → recommend bumping **now**, as a priority. Name the exact upstream commit and the validation that must pass.
- **Benign drift** (no relevance — CI, docs, unrelated ops/platforms) → still recommend bumping to the remote HEAD this run examined, as low-priority baseline hygiene. It keeps HEAD converged so the next run's window stays small instead of re-reporting the same commits, and it avoids a large, risky big-bang jump when a critical fix eventually does land.
- **Up to date** → nothing to do.

Every bump — relevant or benign — is **gated on the project's validation suite** (see [reference.md](reference.md)), never blind. The skill only recommends; the user runs the validated bump as a normal code change. If validation fails, the recommendation flips to "hold and report the break." A user may also deliberately freeze a pin for reproducibility — a valid choice, with the accepted cost that this repo's drift re-reports every run until the pin moves.

## Rules

- Always diff against the local checkout HEAD at run time — never store or compare against a prior run. Convergence comes from advancing the pin (the Recommendation policy), not from a skill-local state file.
- Report "up to date" explicitly rather than dropping a repo, so repeated runs stay consistent.
- Do not analyze repos outside the monitor list unless the user names one.
- Read-only: no pin changes, no `git checkout` inside tracked repos, no commits. Advancing a pin is a normal user-triggered code change afterward.
- All project specifics — monitor list, hosts, owners, reconciliation source, relevance lenses, auth notes — are in [reference.md](reference.md).
