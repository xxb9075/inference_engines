"""Read the Hugging Face repository and the pinned revision of a model from ``models/catalog.toml``.

The scripts of this directory load the model at the revision that the catalog pins, so a run reads the same
weights, tokenizer, and chat template as the runs that the notes report. Download the model first:

    uv run python -m models.src.fetch qwen3_5_2b
"""

import tomllib
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[3] / "models" / "catalog.toml"
DEFAULT_MODEL = "qwen3_5_2b"


def model_ref(name: str = DEFAULT_MODEL) -> tuple[str, str]:
    """Return the repository and the revision of one model of the catalog.

    Args:
        name: The name of the model in the catalog.

    Returns:
        The Hugging Face repository (e.g. ``Qwen/Qwen3.5-2B``) and the commit of that repository.
    """
    with CATALOG.open("rb") as file:
        entry = tomllib.load(file)["models"][name]
    return entry["repo"], entry["revision"]
