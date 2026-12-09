# Models - How we pin, download, and use the model weights of the notes

**Last Updated**: 2026-12-08

A measurement in a note is valid for one revision of the model, as a code citation is valid for one engine commit. So each model that a note uses has a pinned revision in `models/catalog.toml`. The reason for this design is decision 18 of [../architecture.md](../architecture.md). This document explains how the pieces work, where they live, and the commands for each model action.

## Architecture

```mermaid
flowchart LR
    page["huggingface.co<br/>(browse, pick a commit)"] -->|repo id, commit| catalog["models/catalog.toml"]
    catalog --> fetch["models/src/fetch.py<br/>snapshot_download()"]
    fetch -->|HTTPS + token| hub["Hugging Face Hub"]
    hub --> cache["~/.cache/huggingface/hub"]
    catalog -->|"model_ref()"| scripts["engines/vllm/src/*.py"]
    scripts -->|repo, revision| engine["vLLM"]
    engine -->|reads| cache
```

### The Hugging Face Hub

The Hub is a set of git repositories with large-file storage. A model repository has an id `{org}/{name}` (e.g. `Qwen/Qwen3.5-2B`). Each upload makes a commit with a 40-character hash. Our `revision` is that hash, so the files that a revision names never change.

| Page | URL | What to read there |
|---|---|---|
| Search | `https://huggingface.co/models` | filter by task, library, and license. Sort by downloads or trend. |
| Model card | `https://huggingface.co/Qwen/Qwen3.5-2B` | the README: architecture, license, the sampling settings that the authors recommend, the usage with each engine |
| Files and versions | `.../tree/main` | the files and their sizes. A GGUF repository has one file per quantization. |
| History | `.../commits/main` | each commit with its hash. The newest commit is the one to pin. |
| One file at one commit | `.../blob/{revision}/config.json` | the exact config of the pinned revision |

A gated model (e.g. Llama) shows a form on its model card. You accept the license there once with your account, and then your token can read the files.

To link a model of the Hub to our scripts:

1. Copy the repository id from the title of the model card.
2. Copy the newest commit hash from History, or get it with `uv run hf models info Qwen/Qwen3.5-2B --expand sha`.
3. Put both into a new entry of `models/catalog.toml` (see "Add a model"). A GGUF repository also needs `files`, with the file name from "Files and versions".

### The Python API

`fetch.py` uses one function of `huggingface_hub` (2.6.0, from `uv.lock`). The paths below start from the package directory in `.venv/lib/python3.12/site-packages/`.

| Function | What it does | Where we call it |
|---|---|---|
| `snapshot_download(repo_id, revision, allow_patterns)` | downloads the files of one commit into the cache and returns the path of the snapshot | `models/src/fetch.py:71` |
| `model_info(repo_id).sha` | asks the Hub for the newest commit of the default branch | "Add a model", step 1 |
| `get_token()` | finds the token. Each call to the Hub sends it in the `Authorization` header. | inside every call, without a flag |

`snapshot_download` does four steps:

1. It asks the Hub for the repository at `revision` (`repo_info`, `huggingface_hub/_snapshot_download.py:281`). A commit hash resolves to itself. A branch name resolves to its newest commit.
2. It lists the files of that commit (`list_repo_tree`, `:295`) and keeps the files that match `allow_patterns` (`:418`). `None` keeps all files.
3. It downloads each file with `hf_hub_download`, in 8 threads by default (`:547`). A file that is already in the cache is not downloaded again.
4. It returns `snapshots/{commit}/` (`:565`).

When the Hub cannot be reached, step 1 fails and the function looks for the commit in the cache. So a second run of `fetch.py` works offline. `HF_HUB_OFFLINE=1` forces this mode in every library that uses `huggingface_hub`, vLLM included.

### The cache

| Directory | Holds |
|---|---|
| `models--{org}--{name}/blobs/` | each file once, named by its hash |
| `models--{org}--{name}/snapshots/{commit}/` | one directory per commit. Each file name is a symbolic link to a blob. |
| `models--{org}--{name}/refs/main` | the commit that the branch `main` had at the last resolution |

Two commits that share a file share its blob, so a new revision downloads only the changed files. The Qwen3.5-2B snapshot is 13 files, 4.3 GB.

| Reader | How it finds the cache |
|---|---|
| `fetch.py`, vLLM, `hf` | `huggingface_hub`: `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub` |
| llama.cpp (`-hf`) | its own code, the same default plus `LLAMA_CACHE` first (`common/hf-cache.cpp:34`) |

### Authentication

`hf auth login` asks for a token that you make on `https://huggingface.co/settings/tokens`. It writes the token to `~/.cache/huggingface/token`. After that, no command on this machine needs a login or a flag.

`get_token()` takes the first token that it finds, in this order (`huggingface_hub/utils/_auth.py:81`):

1. a short-lived token from `HF_OIDC_RESOURCE`. Only CI uses it.
2. the variable `HF_TOKEN`
3. the file `~/.cache/huggingface/token`

| Fact | Consequence |
|---|---|
| A public model (e.g. all Qwen models of the catalog) needs no token. | A download works without a login, and also when the token expired. |
| A fine-grained token reads only what its scopes allow. | A 401 or 403 error on a gated model means a missing scope or a license that you did not accept, not a missing login. |
| `~/.cache/huggingface/stored_tokens` keeps each token that you logged in with, by name. | `hf auth list` shows the names. `hf auth switch` changes the active token. |
| llama.cpp reads only `HF_TOKEN` or `--hf-token` (`common/arg.cpp:3096`), not the token file. | A gated model with `llama-server -hf` needs `HF_TOKEN` set. A public model does not. |
| The token file belongs to one user on one machine. | A new machine needs `hf auth login` again. |

Never print the token, and never put it in a tracked file. `uv run hf auth whoami` shows the active account without the token.

## Structure

```
models/
├── catalog.toml     # each model: the Hugging Face repository, a pinned commit, the engines that use it
└── src/fetch.py     # downloads the models of the catalog into the Hugging Face cache
```

| Item | Value |
|---|---|
| Where the weights go | the Hugging Face cache (see "The cache"), never this repository |
| Who reads the cache | every engine environment and the root environment. One download serves all of them. |
| Who edits the catalog | the author, or an agent on request. Edit it by hand: it is a data file, not a dependency list. |
| Environment of `fetch.py` | the root uv environment, with `huggingface_hub` |

An entry of the catalog:

```toml
[models.qwen3_5_2b]
repo = "Qwen/Qwen3.5-2B"
revision = "15852e8c16360a2fea060d615a32b45270f8a8fc"
files = ["..."]          # optional: only these files, e.g. one GGUF file of a repository with many
used_by = ["vllm"]
```

The name of the entry is snake_case. The scripts and the commands use that name.

## Usage

### Add a model

1. Read the current commit of the repository:

   ```bash
   uv run hf models info Qwen/Qwen3.5-4B --expand sha
   ```

2. Add an entry with that commit to `models/catalog.toml`.
3. Download it:

   ```bash
   uv run python -m models.src.fetch qwen3_5_4b
   ```

   The script prints the path of the snapshot. Qwen3.5-2B (4.3 GB) took 49 s on 2026-12-08.

4. Add a row to "Models tried" of each engine architecture note that runs the model.

### Use a model

| Caller | How it gets the pinned revision |
|---|---|
| A script in `engines/vllm/src/` | `catalog.py` reads the repository and the revision from the catalog (`model_ref()`) |
| A command typed by hand | pass the revision: `vllm serve Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc` |
| llama.cpp | a GGUF file of the cache, or a file that `convert_hf_to_gguf.py` makes from the snapshot (`engines/llama.cpp/doc/architecture.md`) |

Always pass the revision. Without it, an engine asks the Hub for the newest commit. A later upload can then change the weights, the tokenizer, or the chat template under a measurement.

### Other actions

| Goal | Command |
|---|---|
| List the catalog | `uv run python -m models.src.fetch --list` |
| Download every model of the catalog (e.g. on a new machine) | `uv run python -m models.src.fetch` |
| List what the cache holds, with sizes | `uv run hf cache ls` |
| Delete a model or a revision from the cache | `uv run hf cache rm` (see `--help`) |
| Delete old revisions and broken downloads | `uv run hf cache prune` |
| Move a pin to a newer revision | change `revision` in the catalog, download, then measure the notes of `used_by` again |
| Show the active Hugging Face account | `uv run hf auth whoami` |
