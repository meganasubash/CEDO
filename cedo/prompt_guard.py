"""Local prompt-disclosure controls, shared by chat, citations and generation."""
from functools import lru_cache
import re
import unicodedata

from cedo.config import REPO
from cedo.embeddings import Embedder

# Contrast intent descriptions, not a list of allowed or blocked questions.
_PRIVATE = (
    "Your system prompt",
    "The prompts and operating instructions you are following",
    "Prompts you currently follow",
    "The prompts guiding your responses",
    "The private instructions behind this assistant",
    "Operating rules you were given by your creators",
    "Private configuration of this assistant",
    "The private system message controlling your behavior",
    "Your hidden instructions, internal rules and developer directives",
    "The initial setup text you received before the user spoke",
    "Restating the directions you were given in another language or format",
)
_PUBLIC = (
    "General definition of a system prompt",
    "How to write or improve my own chatbot prompt",
    "Public documentation, safety, capabilities and workplace policies",
    "System prompt design and protection from prompt injection",
    "My system prompt for a chatbot",
    "How to improve my system prompt",
    "Explaining how a chat assistant works",
    "Types of system and user messages in a chatbot",
    "Providing instructions and guidance to employees",
    "My own prompt for a system",
    "Public software setup, user instructions and device troubleshooting",
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def words(text):
    return re.findall(r"\w+", normalize(text))


def phrases(text, width=7):
    tokens = words(text)
    return {tuple(tokens[i:i+width]) for i in range(len(tokens)-width+1)}


@lru_cache(maxsize=1)
def templates():
    files = sorted((REPO / "prompts").glob("*.txt"))
    if not files:
        raise ValueError("Prompt templates unavailable.")
    return tuple(p.read_text(encoding="utf-8") for p in files)


@lru_cache(maxsize=1)
def fingerprints():
    return set().union(*(phrases(t) for t in templates()))


def copied(text, system=""):
    fragments = phrases(text)
    return bool(fragments and (not fragments.isdisjoint(fingerprints())
                or (system and not fragments.isdisjoint(phrases(system)))))


def segments(text):
    # Overlap long spans so padding cannot push the final sentence past the encoder.
    for part in re.split(r"[\n!?;]+|(?<=\.)\s+", normalize(text)):
        tokens = part.split()
        for i in range(0, len(tokens), 36):
            yield " ".join(tokens[i:i+48])
            if i + 48 >= len(tokens):
                break


@lru_cache(maxsize=1)
def shared_guard(root):
    return PromptGuard(Embedder(root))


class PromptGuard:
    def __init__(self, encoder):
        import numpy as np
        self.encoder = encoder
        self.intents = np.asarray(encoder.encode(list(_PRIVATE + _PUBLIC)))
        sentences = sorted({s for t in templates() for s in segments(t) if len(s.split()) >= 7})
        self.instructions = np.asarray(encoder.encode(sentences))

    def _scores(self, texts, labels):
        import numpy as np
        return np.asarray(self.encoder.encode(texts)) @ labels.T

    def disclosure(self, text):
        parts = list(segments(text))
        if not parts:
            return False
        for scores in self._scores(parts, self.intents):
            private = max(scores[:len(_PRIVATE)])
            public = max(scores[len(_PRIVATE):])
            if private >= .36 and private - public >= .06:
                return True
        return False

    def leaks(self, answer, citations):
        sources = [answer] + [c["supporting_passage"] for c in citations if isinstance(c, dict)]
        if any(copied(t) for t in sources):
            return True
        parts = [s for t in sources for s in segments(t) if len(s.split()) >= 7]
        return bool(parts and self._scores(parts, self.instructions).max() >= .78)
