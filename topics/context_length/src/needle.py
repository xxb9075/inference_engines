"""Build a long prompt with one fact at a chosen depth, and score the reply of a model.

The prompt is a synthetic log: sentences from a few templates, with names and numbers from a seeded
generator. One sentence, the needle, gives the access code of one vault. The question at the end asks for
that code. The model must find one sentence in up to 262,144 tokens, so the score shows whether a long
context still reaches the model. The text is ours, so no third-party document enters the repository.

The module has no engine and no tokenizer. A caller gives a function that counts the tokens of a list of
chat messages (e.g. the `/tokenize` endpoint of a server), and `build_prompt` fits the prompt to a target
length with it. `retrieval.py` sends the prompts to a server.
"""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

Messages = list[dict[str, str]]
CountTokens = Callable[[Messages], int]

NAMES = [
    "Arden", "Birch", "Calder", "Dunmore", "Ellis", "Fenwick", "Garrow", "Hale", "Ingram", "Jarvis",
    "Kendal", "Lowry", "Marlow", "Norcott", "Orwin", "Pryce", "Quill", "Rowan", "Selby", "Thorne",
]  # fmt: skip
GOODS = ["copper wire", "grain", "lamp oil", "salt", "timber", "wool", "glass", "rope", "tea", "iron nails"]
TEMPLATES = [
    "On day {day}, the station at {name} received {n} crates of {good}.",
    "The clerk of {name} counted {n} sacks of {good} at the end of day {day}.",
    "A cart from {name} brought {n} bundles of {good} to the north gate on day {day}.",
    "The ledger of {name} shows that {n} units of {good} left the store on day {day}.",
    "On day {day}, the inspector at {name} rejected {n} boxes of {good} because the seals were broken.",
]
VAULTS = ["amber", "cobalt", "crimson", "emerald", "indigo", "ivory", "jade", "onyx", "scarlet", "silver"]
INSTRUCTION = "Read the log below. A question about the log follows it."


@dataclass(frozen=True)
class Needle:
    """One fact that the prompt hides, and the question that asks for it."""

    vault: str
    code: str

    @property
    def sentence(self) -> str:
        """The sentence that the prompt hides."""
        return f"The access code of the {self.vault} vault is {self.code}."

    @property
    def question(self) -> str:
        """The question after the log."""
        return f"What is the access code of the {self.vault} vault? Answer with the number only."


@dataclass(frozen=True)
class Prompt:
    """A prompt that `build_prompt` made, with its facts."""

    messages: Messages
    needle: Needle
    sentences: int
    position: int
    tokens: int


def make_needle(seed: int) -> Needle:
    """Return the needle of one seed: a vault name and a code of 7 digits."""
    rng = random.Random(seed)
    return Needle(vault=rng.choice(VAULTS), code=str(rng.randrange(1_000_000, 10_000_000)))


def filler(count: int, seed: int) -> list[str]:
    """Return `count` log sentences. The same seed gives the same sentences in the same order."""
    rng = random.Random(seed)
    return [
        rng.choice(TEMPLATES).format(
            day=index + 1, name=rng.choice(NAMES), n=rng.randrange(2, 999), good=rng.choice(GOODS)
        )
        for index in range(count)
    ]


def compose(sentences: list[str], needle: Needle, depth: float) -> tuple[Messages, int]:
    """Put the needle into the log at a depth and return the chat messages and the index of the needle.

    Args:
        sentences: The log sentences.
        needle: The fact to hide.
        depth: The place of the needle as a fraction of the log, from 0.0 (first) to 1.0 (last).

    Returns:
        One user message with the instruction, the log and the question, and the sentence index of the needle.
    """
    position = round(depth * len(sentences))
    log = [*sentences[:position], needle.sentence, *sentences[position:]]
    content = f"{INSTRUCTION}\n\n" + " ".join(log) + f"\n\n{needle.question}"
    return [{"role": "user", "content": content}], position


def build_prompt(target: int, depth: float, seed: int, count_tokens: CountTokens) -> Prompt:
    """Make the longest prompt that is not longer than `target` tokens.

    The function first estimates the tokens of one sentence from a sample of 200 sentences, and then
    corrects the count of sentences with a bisection on the real count of `count_tokens`.

    Args:
        target: The largest prompt length in tokens, the chat template included.
        depth: The place of the needle as a fraction of the log.
        seed: The seed of the log and of the needle.
        count_tokens: A function that returns the token count of a list of chat messages.

    Returns:
        The prompt, its needle, the count of log sentences, the index of the needle, and its real length.
    """
    needle = make_needle(seed)

    def length(count: int) -> int:
        return count_tokens(compose(filler(count, seed), needle, depth)[0])

    base = length(0)
    per_sentence = (length(200) - base) / 200
    low, high = 0, max(1, int((target - base) / per_sentence * 1.05) + 1)
    while length(high) <= target:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        if length(middle) <= target:
            low = middle
        else:
            high = middle
    messages, position = compose(filler(low, seed), needle, depth)
    return Prompt(messages=messages, needle=needle, sentences=low, position=position, tokens=length(low))


def found(reply: str, needle: Needle) -> bool:
    """True when the reply contains the code of the needle as one number."""
    return needle.code in re.findall(r"\d+", reply.replace(",", ""))


def repeated_fraction(text: str, n: int = 4) -> float:
    """Return the fraction of word n-grams of `text` that are a repeat of an earlier n-gram.

    A normal reply has few repeats. A reply that loops on one phrase has a fraction near 1.
    """
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)
