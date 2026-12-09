# pull_upstream — Project Reference
# Workspace: inference_engines

This table is the monitor list. Paths are relative to the repository root. Every entry is a **submodule** that the root `.gitmodules` pins. There are no standalone clones.

## Monitor list

| Path | Fork (`origin`) | Original project (`upstream`) | Tracked branch | Host | Kind | Category |
|---|---|---|---|---|---|---|
| `engines/vllm/vllm` | `xxb9075/vllm` | `vllm-project/vllm` | `main` | github.com | submodule | engine, runs here (`engines/vllm/env`) |
| `engines/sglang/sglang` | `xxb9075/sglang` | `sgl-project/sglang` | `main` | github.com | submodule | engine, environment not built |
| `engines/llama.cpp/llama.cpp` | `xxb9075/llama.cpp` | `ggml-org/llama.cpp` | `master` | github.com | submodule | engine, runs here (`engines/llama.cpp/env`) |
| `engines/DeepInfer/DeepInfer` | `xxb9075/DeepInfer` | `deepseek-ai/DeepInfer` | `main` | github.com | submodule | engine, read-only on this machine |

## Which remote to fetch
The skill body says `git fetch origin <tracked-branch>`. In this project `origin` is the fork, and the fork moves only when the user synchronizes it. Fetch the original project and compare against it:

```bash
LOCAL_HEAD=$(git rev-parse HEAD)
git fetch upstream <tracked-branch> --tags --quiet
REMOTE_HEAD=$(git rev-parse upstream/<tracked-branch>)
git log --oneline "$LOCAL_HEAD..$REMOTE_HEAD"
```

If a submodule has no remote `upstream`, add it with the command in `engines/CLAUDE.md` and report that. Use the `upstream` owner and repo for the `gh api` calls.

## Reconciliation rule
- The rows come from the root `.gitmodules`. Each run, read that file and append a row for any submodule path that the table does not have. Take the fork from `.gitmodules`, and the original project from `gh api repos/<fork> --jq .parent.full_name`. Report anything added.
- A submodule that is not an engine (none today) gets the category "library" and has no fork: fetch `origin`.
- The submodule names in `.gitmodules` are the engine names (`vllm`, `sglang`, `llama.cpp`, `DeepInfer`). Each path is `engines/{engine}/{engine}`.
- Never remove a row for a repo that vanished without confirming with the user.
- The nested submodules in `engines/DeepInfer/DeepInfer/vendor/` are not monitored.

## Where the digest goes
The skill body prints one block per repo. That block is the digest. No file stores it. When the user wants to follow a pull request or an issue, propose a task for `doc/todo.md` with its link. When a commit touches a file that a note cites, name the note in the block.

The user can widen a run: "all pull requests about <subject>" or "issues with the label <label>". Then add the search to the `gh api` calls of that run and report the result in the same block.

## Contribution candidates
When the user looks for a place to contribute, add one list to the block: open issues of the original project that touch a subsystem or a technique that the notes already cover. Use `gh api "search/issues?q=repo:<owner>/<repo>+is:issue+is:open+<terms>"`. A candidate is only a pointer. The rules for a change are in `engines/CLAUDE.md` (Change and contribute).

## Relevance lens
These engines land many commits each day, so most drift is not relevant. Judge by what this repository has studied:

- **Cited files** — collect the engine paths that the notes cite, from the structure notes of that engine and from its subsection in each topic note: `grep -hoE '[A-Za-z0-9_./-]+:[0-9]+' engines/<engine>/doc/*.md $(find topics -path '*/doc/*.md')`. In a topic note, count only the citations below the heading of that engine in `## Implementation in Inference Engines`. A commit that touches a cited file is relevant: its `path:line` citations may be stale.
- **Model support** — a commit or PR that adds a model architecture or a new attention backend is relevant as a candidate for a new topic.
- **Active topics** — a commit or PR whose subject matches a topic of the active week in `doc/todo.md` (e.g. KV cache, attention backend, scheduler) is relevant as reading material, even when no note cites the file yet.
- **Environment** — for an engine with an environment in `engines/<engine>/env/`, a change to its build inputs (`pyproject.toml`, `requirements/`, `setup.py`, `CMakeLists.txt`) is relevant: the environment must be built again.
- Everything else (CI, other hardware backends, unrelated models) is benign drift.

## Recommendation policy for this project
The policy of the skill body defaults toward a bump. Here a pin is also the reference of the notes, and each pin is a release tag of the original project (`doc/architecture.md`, decision 5). So:

- Name the newest release tag in each block: `gh api repos/<owner>/<repo>/releases/latest --jq .tag_name`, and the newest tag of the form of that project (`git tag --sort=-creatordate`). A vLLM tag can exist one or more days before its GitHub release and its PyPI upload. llama.cpp marks its `b<number>` builds as pre-releases. Its releases are the `v` tags.
- Recommend a move only to a newer release tag, never to the head of the tracked branch. The commit count of the block still runs from the pin to the head, as the skill body says.
- A project without releases (DeepInfer today) keeps a commit of its default branch.
- An engine with **no engine note yet**: recommend a move to the newest release tag, low priority.
- An engine with **notes**: recommend a bump only at the start of a new topic or when a relevant change landed. State how many cited files changed.
- Never recommend a bump in the middle of a topic that is in progress in `doc/todo.md`.

## How a bump is done (a user-triggered change, after this skill)
```bash
git -C engines/<engine>/<engine> fetch upstream tag <tag>
git -C engines/<engine>/<engine> checkout <tag>
git -C engines/<engine>/<engine> push origin refs/tags/<tag>      # the fork must have the commit that the root pins
git add engines/<engine>/<engine>                                 # the pin move, its own commit
```
A vLLM or SGLang release tag is on a release branch, and that branch can change files in `.github/workflows/`. GitHub then refuses the push of the tag unless the token has the permission Workflows (read and write).

## Validation before a bump
- **vLLM** — build the environment again and serve one request:
  ```bash
  engines/vllm/env/install.sh
  ```
  Then follow "Online serving" in `engines/vllm/doc/architecture.md`. Then run the engine tests against that server: `ENGINE_BASE_URL=http://127.0.0.1:8000 uv run pytest -m engine engines/vllm`. The install takes the wheel that vLLM published for the pinned commit (`VLLM_PRECOMPILED_WHEEL_COMMIT` in `install.sh`). It stops with an error when that commit has no wheel. If it stops, hold the pin and report.
- **llama.cpp** — build again with `engines/llama.cpp/env/install.sh`. It makes the CUDA and the CPU build. Then follow "Online serving" in `engines/llama.cpp/doc/architecture.md`, run `ENGINE_BASE_URL=http://127.0.0.1:8080 uv run pytest -m engine engines/llama.cpp`, and run the `llama-bench` commands of that note.
- **SGLang** — no environment yet. Validation is the note check only.
- **DeepInfer** — read-only. Validation is the note check only.
- **Note check, every engine** — for each `path:line` in `engines/<engine>/doc/*.md` and in the subsection of that engine in each topic note (`find topics -path '*/doc/*.md'`), confirm that the line still holds the cited code. Update `**Commit**` or `**Commits**` in each note.

## gh auth note
All monitored repos are public, so the read-only `gh api` calls work with any login. The prefix `GIT_CONFIG_NOSYSTEM=1` in the skill body is not necessary on this machine and does no harm. The push to the fork in a bump needs the credentials of `xxb9075`.
