"""Make text look like real speech-to-text output.

Agents tested on clean typed text pass; the same agent fails on "uh can you come tuesday
at nine thirty". These deterministic, seeded transforms reproduce common ASR artifacts.
"""

from __future__ import annotations

import random
import re

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty"}
FILLERS = ["um", "uh", "like", "so", "you know"]
HOMOPHONES = {"two": "to", "to": "two", "for": "four", "four": "for", "here": "hear", "there": "their",
              "right": "write", "know": "no", "weak": "week", "week": "weak", "ate": "eight"}


def number_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    return TENS[tens * 10] + ("" if ones == 0 else f" {ONES[ones]}")


def spoken_times(text: str) -> str:
    """9:30 -> nine thirty, 10:00 am -> ten a m, 2pm -> two p m"""
    def repl(m: re.Match) -> str:
        h, mins, ampm = int(m.group(1)), m.group(2), (m.group(3) or "").lower().replace(".", "")
        out = number_words(h)
        if mins and mins != "00":
            mi = int(mins)
            out += f" oh {number_words(mi)}" if mi < 10 else f" {number_words(mi)}"
        if ampm:
            out += " " + " ".join(ampm)
        return out
    return re.sub(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap]\.?m\.?)?(?=\W|$)", lambda m: repl(m) if (m.group(2) or m.group(3)) else m.group(0), text, flags=re.I)


def asr_style(text: str) -> str:
    """Lowercase, no punctuation except apostrophes: how most streaming STT emits text."""
    return re.sub(r"[^\w\s']", "", text.lower()).strip()


def add_fillers(text: str, rng: random.Random, rate: float = 0.15) -> str:
    words = text.split()
    out = []
    for i, w in enumerate(words):
        if i == 0 and rng.random() < 0.5 or i > 0 and rng.random() < rate:
            out.append(rng.choice(FILLERS))
        out.append(w)
    return " ".join(out)


def swap_homophones(text: str, rng: random.Random, rate: float = 0.5) -> str:
    return " ".join(HOMOPHONES[w] if w in HOMOPHONES and rng.random() < rate else w for w in text.split())


def drop_word(text: str, rng: random.Random, rate: float = 0.06) -> str:
    words = text.split()
    kept = [w for w in words if len(w) <= 3 or rng.random() >= rate]  # drop only longer words
    return " ".join(kept) if kept else text


PROFILES = {
    "none": [],
    "asr": [spoken_times, asr_style],
    "noisy": [spoken_times, asr_style, add_fillers, swap_homophones],
    "harsh": [spoken_times, asr_style, add_fillers, swap_homophones, drop_word],
}


def perturb(text: str, profile: str, seed: int) -> str:
    rng = random.Random(seed)
    for fn in PROFILES[profile]:
        text = fn(text, rng) if fn.__code__.co_argcount > 1 else fn(text)
    return text
