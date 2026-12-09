"""Download the models of ``models/catalog.toml`` into the Hugging Face cache, at their pinned revisions.

The engines read the same cache, so one download serves every engine environment. From the repository root:

    uv run python -m models.src.fetch                 # every model of the catalog
    uv run python -m models.src.fetch qwen3_5_2b      # one model, by its name in the catalog
    uv run python -m models.src.fetch --list          # the names, the repositories, and the revisions
"""

import argparse
import tomllib
from pathlib import Path
from typing import NotRequired, TypedDict

from huggingface_hub import snapshot_download

CATALOG = Path(__file__).resolve().parents[1] / "catalog.toml"


class ModelEntry(TypedDict):
    """One model of the catalog."""

    repo: str
    revision: str
    files: NotRequired[list[str]]
    used_by: NotRequired[list[str]]


def load_catalog(path: Path = CATALOG) -> dict[str, ModelEntry]:
    """Read the catalog.

    Args:
        path: The path of the catalog file.

    Returns:
        The entries by their name in the catalog.
    """
    with path.open("rb") as file:
        return tomllib.load(file)["models"]


def parse_args(catalog: dict[str, ModelEntry]) -> argparse.Namespace:
    """Parse the command line.

    Args:
        catalog: The catalog. Its names are the valid model names.

    Returns:
        The parsed arguments. ``names`` holds every name of the catalog when the command line gives none.
    """
    parser = argparse.ArgumentParser(description="Download the models of models/catalog.toml.")
    parser.add_argument("names", nargs="*", metavar="name", help=f"one of {', '.join(catalog)}; default: all")
    parser.add_argument("--list", action="store_true", help="print the catalog and download nothing")
    args = parser.parse_args()
    unknown = [name for name in args.names if name not in catalog]
    if unknown:
        parser.error(f"not in {CATALOG.name}: {', '.join(unknown)}")
    args.names = args.names or list(catalog)
    return args


def main() -> None:
    """Download each selected model and print the local path of its snapshot."""
    catalog = load_catalog()
    args = parse_args(catalog)
    for name in args.names:
        entry = catalog[name]
        if args.list:
            print(f"{name}: {entry['repo']} @ {entry['revision'][:10]}, used by {', '.join(entry.get('used_by', []))}")
            continue
        path = snapshot_download(entry["repo"], revision=entry["revision"], allow_patterns=entry.get("files"))
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
