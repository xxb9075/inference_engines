# Git workflow - How we commit, merge, push, and change engine code

**Last Updated**: 2026-12-18

This document gives the git setup of this repository and the commands for each git action. Today the repository has one author. The author merges a branch into `main` on the local machine and pushes `main`. The flow with pull requests is for later, when more people work on the repository.

## Architecture

```mermaid
flowchart LR
    R[this repository] -->|push main| RO[origin<br/>xxb9075/inference_engines]
    R -->|pins a commit of| S[submodule<br/>engines/engine/engine]
    S -->|fetch tags, new commits| U[upstream<br/>the original project]
    S -->|push study branches, tags| F[origin<br/>the fork of xxb9075]
    F -->|pull request| U
```

### Remotes

| Repository | `origin` | `upstream` | Default branch |
|---|---|---|---|
| this repository | `https://github.com/xxb9075/inference_engines.git` | none | `main` |
| `engines/vllm/vllm` | `https://github.com/xxb9075/vllm.git` | `https://github.com/vllm-project/vllm.git` | `main` |
| `engines/sglang/sglang` | `https://github.com/xxb9075/sglang.git` | `https://github.com/sgl-project/sglang.git` | `main` |
| `engines/llama.cpp/llama.cpp` | `https://github.com/xxb9075/llama.cpp.git` | `https://github.com/ggml-org/llama.cpp.git` | `master` |
| `engines/DeepInfer/DeepInfer` | `https://github.com/xxb9075/DeepInfer.git` | `https://github.com/deepseek-ai/DeepInfer.git` | `main` |

- All remotes use HTTPS. Do not change a remote to SSH: the SSH key of each study machine belongs to a different account.
- The root pins a release tag of the original project, and the fork has that tag (`git push origin refs/tags/<tag>` in the submodule). A project without releases (DeepInfer) is pinned to a commit of its default branch that is also on the fork. A new clone can then check out every submodule.
- A push of the root never pushes a submodule.
- Manage a submodule only with the commands of git: `git submodule` to add, update, or remove one, and `git mv` to move one. Never edit `.gitmodules` by hand.

## Structure

### Identity and credentials

The default identity of each machine belongs to the work account. `~/.gitconfig` includes `~/.gitconfig-xxb9075` for this repository only. That file sets `user.name xxb9075`, `user.email xxb9075@gmail.com`, the GitHub username `xxb9075`, and the credential helper `store --file ~/.git-credentials-xxb9075`. The include also covers the submodules, because their git data is in `.git/modules/` of the repository.

| Machine | Include in `~/.gitconfig` | Token in `~/.git-credentials-xxb9075` | `gh` |
|---|---|---|---|
| Linux workstation | `[includeIf "gitdir:~/ai_study/"]` | a fine-grained personal access token of `xxb9075` with "Contents: read and write" on `inference_engines` and the four forks | the work account |
| MacBook Pro | `[includeIf "gitdir:~/Documents/inference_engines/"]` | the token of the `gh` login of `xxb9075` | both accounts. `gh auth switch --user <account>` selects one. |

- At the first push, git asks for a password. Paste the token. The credential helper then writes it to `~/.git-credentials-xxb9075`, and the next pushes do not ask again.
- On the Mac, the git of Xcode also has the `osxkeychain` helper. An empty `helper =` line before the `store` line in `~/.gitconfig-xxb9075` removes it for this repository.
- `gh auth login` from inside the repository, with "Authenticate Git with your GitHub credentials", writes the token of its login through the same helper. The solo flow does not need `gh`.

Check the identity before the first commit of a new clone:

```bash
git config user.email        # expected: xxb9075@gmail.com
```

## Usage

### Solo flow

One change is one branch. The branch becomes one commit on `main`.

```mermaid
flowchart LR
    B[branch<br/>type/short-name] -->|/commit| C[commits on the branch]
    C -->|git merge --squash| M[one commit on main]
    M -->|git push origin main| O[origin/main]
    M -->|git branch -D| D[branch deleted]
```

```bash
git switch main && git pull --ff-only origin main      # start from the latest main
git switch -c notes/kv_cache                           # or let /commit make the branch
# work, then /commit one or more times
git switch main
git merge --squash notes/kv_cache                      # stage the whole branch as one change
cp topics/kv_cache/doc/videos/kv_cache/handover/kv_cache_slides.pdf doc/progress/inference_engine/   # the folder of the group of the task
# mark the todo lines of the task as finished, then: git add doc/progress doc/todo.md
git commit                                             # write a new [type] subject and a body of bullets
git push origin main
git branch -D notes/kv_cache                           # -D: a squash merge never satisfies the check of -d
```

- **Commit format**: `[type] description`, then one bullet per logical change. No AI attribution. The types:

  | Type | For |
  |---|---|
  | `notes` | a topic note, an engine architecture note, or a module study note, with its code, tests, figures, and records |
  | `feat`, `fix`, `refactor`, `test` | our code in a `src/` or `test/` directory, without a note |
  | `docs` | README, `CLAUDE.md`, `doc/architecture.md`, `doc/todo.md` |
  | `chore` | a move of a submodule pin, an `env/install.sh`, tool configuration |
  | `release` | a release |

- **One finished task, one commit on `main`.** The commit holds the notes and the code of the task, its todo lines marked as finished, and the slides of its video in the folder of its group in `doc/progress/`. Fold `doc/todo.md` into the commit of the work that it reports, never commit it alone.
- **Squash by default.** `main` then has one commit per branch, which is also the result of a squash merge of a pull request later.
- **Keep a branch unsquashed only when its commits must stay apart**, for example a move of a submodule pin next to other work. Then use `git merge --ff-only <branch>`.
- **Push only `main`.** A branch stays local unless it must be backed up.

### Other actions

| Goal | Commands |
|---|---|
| Start a session | `git switch main && git pull --ff-only origin main`, then `git submodule status`. A line that starts with `+` means that a submodule is not at its pin. |
| See what changed in the engines | `/pull-upstream`. It reports a digest and changes nothing. |
| Move a pin | `git -C engines/<engine>/<engine> fetch upstream tag <tag>`, `git -C engines/<engine>/<engine> checkout <tag>`, `git -C engines/<engine>/<engine> push origin refs/tags/<tag>` (the fork must have the pinned commit), then `git add engines/<engine>/<engine>`. Build the environment again, check the citations, and commit the move alone as `[chore]`. |
| Change engine code for study | `git -C engines/vllm/vllm switch -c study/<topic>`, then commit inside the submodule. `git submodule update engines/vllm/vllm` returns to the pin. |
| Back up a study branch | `git -C engines/vllm/vllm push -u origin study/<topic>`. It goes to the fork, never to the original project. |
| Contribute to an original project | Branch from `upstream/<default branch>` inside the submodule, push to the fork, and open a pull request from `xxb9075:<branch>`. This needs `gh` as `xxb9075`. The rules of the project apply (`engines/CLAUDE.md`, Change and contribute). |
| Clone on another machine | `git clone --recurse-submodules https://github.com/xxb9075/inference_engines.git`, then the `remote add upstream` commands and the tag fetch in `engines/CLAUDE.md`, and the identity of the machine (Identity and credentials). |

### Flow with pull requests

Use this flow when more people work on the repository. `main` then changes only through pull requests.

| Step | Skill |
|---|---|
| Bring `main` up to date and rebase the branch | `/sync` |
| Commit on the branch | `/commit` |
| Run the checks and push the branch | `/push` |
| Open the pull request (squash and merge only) | `/pr` |
| Read and answer the review | `/review-pr`, `/address-pr` |

Before the first use, log `gh` in to `xxb9075` (`gh auth login`, then `gh auth switch --user xxb9075`). `/push` refuses to push `main`, so it is not part of the solo flow.
