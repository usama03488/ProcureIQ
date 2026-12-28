"""Link a name on a document to the item or supplier it refers to."""
from dataclasses import dataclass

from .text import clean_item, clean_supplier, numbers_conflict, spelling_similarity

ITEM_THRESHOLD = 0.70      # tuned on the tuning half of datasets/item_names.csv
SUPPLIER_THRESHOLD = 0.90  # suppliers often share a first word, so only near-identical names pass
MEANING_WEIGHT = 0.5


@dataclass(frozen=True)
class Match:
    name: str
    best: str | None   # closest known name
    score: float       # 0 to 1
    accepted: bool     # False: show the suggestion to a person


class ItemMatcher:
    """Compares spelling and meaning. Names with conflicting sizes or model numbers never match."""

    def __init__(self, known: list[str], threshold: float = ITEM_THRESHOLD, encoder=None):
        if encoder is None:
            from .meaning import MeaningEncoder
            encoder = MeaningEncoder()
        self.known, self.threshold, self._encoder = list(known), threshold, encoder
        self._clean = [clean_item(n) for n in self.known]
        self._vectors = encoder(self._clean) if self._clean else None

    def match(self, names: list[str]) -> list[Match]:
        if not names or not self.known:
            return [Match(n, None, 0.0, False) for n in names]
        cleaned = [clean_item(n) for n in names]
        meaning = (self._encoder(cleaned) @ self._vectors.T).tolist()
        results = []
        for name, text, row in zip(names, cleaned, meaning):
            scores = [0.0 if numbers_conflict(text, known) else
                      MEANING_WEIGHT * m + (1 - MEANING_WEIGHT) * spelling_similarity(text, known)
                      for known, m in zip(self._clean, row)]
            results.append(_best(name, self.known, scores, self.threshold))
        return results


class SupplierMatcher:
    """Compares spelling only: company names carry no meaning to compare."""

    def __init__(self, known: list[str], threshold: float = SUPPLIER_THRESHOLD):
        self.known, self.threshold = list(known), threshold
        self._clean = [clean_supplier(n) for n in self.known]

    def match(self, names: list[str]) -> list[Match]:
        if not self.known:
            return [Match(n, None, 0.0, False) for n in names]
        return [_best(n, self.known, [spelling_similarity(clean_supplier(n), k) for k in self._clean], self.threshold)
                for n in names]


def _best(name, known, scores, threshold):
    ranked = sorted(range(len(known)), key=scores.__getitem__, reverse=True)
    top = ranked[0]
    tied = len(ranked) > 1 and scores[ranked[1]] == scores[top]
    return Match(name, known[top] if scores[top] > 0 else None, round(scores[top], 3), scores[top] >= threshold and not tied)
