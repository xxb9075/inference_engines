# review_pr — Project Reference
# Workspace: inference_engines

## GitHub owner
`xxb9075`

## Default repo per working directory
| Working directory | Default repo |
|---|---|
| repository root, `doc/`, `topics/`, and our files in `engines/{engine}/` | `xxb9075/inference_engines` |
| `engines/vllm/vllm/` | `xxb9075/vllm` (upstream: `vllm-project/vllm`) |
| `engines/sglang/sglang/` | `xxb9075/sglang` (upstream: `sgl-project/sglang`) |
| `engines/llama.cpp/llama.cpp/` | `xxb9075/llama.cpp` (upstream: `ggml-org/llama.cpp`) |
| `engines/DeepInfer/DeepInfer/` | `xxb9075/DeepInfer` (upstream: `deepseek-ai/DeepInfer`) |

To read a pull request of an original project (a common study task), pass the upstream repo explicitly, e.g. `/review_pr 12345 vllm-project/vllm`.

## GitHub user (you)
`xxb9075`

## gh auth note
All repos above are public, so the read-only `gh api` calls of this skill work with any login. The prefix `GIT_CONFIG_NOSYSTEM=1` in the skill body is not necessary on this machine (`/etc/gitconfig` is readable) and does no harm.
