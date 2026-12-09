# evaluate_ai_parity — Project Reference
# Workspace: inference_engines (`{workspaceFolder}`)

This project uses parity in two places: to prove that an optimized variant in the code of a topic still computes what its baseline computes, and to state how far two engines agree on one model. No check was run yet. The rows below are the planned pairs. Give a row its level only after the first run, and keep the claim that the run supports.

## Pairs and the level that each one claims
| Reference | Candidate | Level | Pass rule |
|---|---|---|---|
| A baseline in `topics/{topic}/src/` (e.g. attention without a KV cache), float32, CPU | The optimized variant in the same topic (e.g. with a KV cache) | planned: numeric tolerance. Bit-exact only when both run the same operations in the same order. | to state before the first run, in the test of the topic |
| The same code on the CPU | The code on a GPU | planned: numeric tolerance | to state before the first run |
| Hugging Face Transformers, the model at `bfloat16` | vLLM with the same model, `temperature` 0 | planned: decision level (the same tokens for a fixed prompt set) | to state before the first run |
| vLLM | SGLang or llama.cpp with the same weights | planned: decision level, then task metric for a quantized GGUF file | to state before the first run |

## The machine that runs each side
Both sides run on the study workstation (`.claude/skills/teach_ai_system/reference.md`). A pair of scripts runs in the root environment (`uv run`). An engine side runs in its own environment in `engines/{engine}/env/`, and the two sides exchange only files or HTTP replies.

## Fixed input sets and metric sets
None yet. When an experiment fixes a prompt set, keep it in `doc/records/inputs/` of the topic and add a row here with its checksum.

## Tools per stage
| Stage | Tool or project script | Command | What to read |
|---|---|---|---|
| Interface | the configuration of the model, the server | `curl http://127.0.0.1:8000/v1/models` | model id, context limit |
| Output, code pair | pytest | `uv run pytest topics/{topic}` (the `test_*.py` files of `test/`) | pass or fail at the stated tolerance |
| Output, engine pair | the OpenAI-compatible API of each server | one request per prompt with `temperature` 0 and a fixed `max_tokens` | the token ids or the text of each side |
| Localization and isolation | forward hooks on the code of the topic, the script `compare.py` of the user-level skill | see the user-level `references/nvidia_gpu.md` | the first tensor that differs |
| Task metric | none yet | | |

## How to dump tensors and map names
- Code of a topic: save each tensor with `np.save` from a forward hook, named `{layer}_{tensor}.npy`.
- Engines: no dump procedure exists yet. An engine side is compared at its output only, until a reading of the engine finds a hook point.

## Known exceptions
- The vLLM server applies the `generation_config.json` of the model as default sampling (`engines/vllm/doc/architecture.md`, Pitfalls). A request without an explicit `temperature` of 0 is not deterministic.
- Whether the output of vLLM depends on the other requests in the batch was not checked. Send one request at a time until an experiment checks it.
- DeepInfer cannot run on this machine, so it is on neither side of a pair.

## Where records are kept
`topics/{topic}/doc/records/parity/<run_id>/record.json`, with dumps in `raw/` next to it. Git tracks `record.json` and ignores `raw/`. `<run_id>` is `YYYYMMDD_{reference}_vs_{candidate}_{subject}`.
