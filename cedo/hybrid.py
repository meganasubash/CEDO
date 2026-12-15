"""In-memory BM25 for the active Chroma snapshot and reciprocal rank fusion."""
from collections import Counter, defaultdict
from math import log1p
import re


def tokens(text):
    # Keep hyphenated identifiers intact. Split snake_case field names.
    return re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.casefold())


class BM25:
    def __init__(self, documents):
        self.postings = defaultdict(list)
        self.lengths = {}
        for identifier, text in documents:
            counts = Counter(tokens(text))
            self.lengths[identifier] = sum(counts.values())
            for word, frequency in counts.items():
                self.postings[word].append((identifier, frequency))
        self.average = sum(self.lengths.values()) / max(1, len(self.lengths))

    def search(self, question, limit):
        scores = Counter()
        for word in dict.fromkeys(tokens(question)):
            postings = self.postings.get(word, ())
            idf = log1p((len(self.lengths) - len(postings) + 0.5) / (len(postings) + 0.5))
            for identifier, count in postings:
                norm = 0.25 + 0.75 * self.lengths[identifier] / self.average
                scores[identifier] += idf * count * 2.2 / (count + 1.2 * norm)
        return [identifier for identifier, _ in scores.most_common(limit)]


def fuse(vector_ids, keyword_ids, limit):
    scores = Counter()
    for ranking in (vector_ids, keyword_ids):
        for rank, identifier in enumerate(ranking, 1):
            scores[identifier] += 1 / (60 + rank)
    return scores.most_common(limit)
