# Push — Project Reference
# Workspace: inference_engines

## Remote and credentials
`origin` is `https://github.com/xxb9075/inference_engines.git`. A push needs the credentials of the account `xxb9075`. The SSH key and the `gh` login of this machine belong to a different account, so do not change the remote to SSH. If git asks for a password, stop and tell the user. Never type or store a token yourself.

## On-push checks
From the repository root:
```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
```
`pytest` exits with code 5 while no topic has a test. Treat code 5 as a pass until the first test exists. The default run deselects the marker `engine`, so no GPU and no server are necessary.

## Skip rules

- Only notes or other Markdown changed → skip all checks; push directly
- Only a submodule pin changed → skip the Python checks; confirm that the pinned commit exists on the fork (`git -C engines/{engine}/{engine} branch -r --contains HEAD` lists an `origin/` branch)
- Only an `engines/*/env/install.sh` changed → `bash -n engines/*/env/install.sh`, then push. A full run of the script is the real check, so run it before the commit.
- Python files changed → run all checks
- C or C++ files of ours changed → also build them with CMake and run `clang-tidy -p <build directory>` on each changed file

## Submodules
A push of the root never pushes a submodule. If the root pins a commit that the fork does not have, push that commit to the fork first, from inside the submodule.
