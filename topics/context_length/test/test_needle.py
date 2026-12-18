"""Tests of the prompt builder and the scorer of the retrieval check, with a word count as the tokenizer."""

from topics.context_length.src.needle import (
    Messages,
    build_prompt,
    compose,
    filler,
    found,
    make_needle,
    repeated_fraction,
)


def count_words(messages: Messages) -> int:
    """A stand-in tokenizer: one token per word. The real counter is the `/tokenize` endpoint."""
    return sum(len(m["content"].split()) for m in messages)


def test_filler_is_deterministic_and_has_no_needle() -> None:
    first = filler(500, seed=7)
    assert first == filler(500, seed=7)
    assert first != filler(500, seed=8)
    assert not any("access code" in sentence for sentence in first)


def test_needle_sits_at_its_depth() -> None:
    needle = make_needle(3)
    sentences = filler(10, seed=3)
    messages, position = compose(sentences, needle, depth=0.5)
    assert position == 5
    body = messages[0]["content"].split("\n\n")[1]
    # The needle follows the fifth sentence, by hand: 5 = round(0.5 x 10).
    assert body.startswith(" ".join(sentences[:5]) + " " + needle.sentence)
    assert compose(sentences, needle, depth=0.0)[1] == 0
    assert compose(sentences, needle, depth=1.0)[1] == 10


def test_build_prompt_is_the_longest_that_fits() -> None:
    target = 5_000
    prompt = build_prompt(target, depth=0.9, seed=11, count_tokens=count_words)
    assert prompt.tokens <= target
    one_more = compose(filler(prompt.sentences + 1, seed=11), prompt.needle, 0.9)[0]
    # One more sentence must go above the target, else the bisection stopped too early.
    assert count_words(one_more) > target
    assert prompt.needle.sentence in prompt.messages[0]["content"]


def test_found_needs_the_whole_code() -> None:
    needle = make_needle(5)
    assert found(f"The code is {needle.code}.", needle)
    assert found(f"{int(needle.code):,}", needle)
    assert not found(needle.code[:-1], needle)
    assert not found(needle.code + "1", needle)


def test_repeated_fraction() -> None:
    assert repeated_fraction("one two three four five six") == 0.0
    # 12 words give 9 four-grams. The phrase repeats every 3 words, so only 3 four-grams are new: 6 / 9.
    looped = "a b c " * 4
    assert abs(repeated_fraction(looped) - 6 / 9) < 1e-12
