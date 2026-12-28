"""Clean names and compare their spelling."""
import re

from rapidfuzz import fuzz

_UNITS = [(r"(\d)\s*(?:\"|''|inches|inch|in)(?![a-z])", r"\1 inch"), (r"(\d)\s*(?:'|feet|foot|ft)(?![a-z])", r"\1 ft"),
          (r"(\d)\s*(?:amps?|a)(?![a-z])", r"\1a"), (r"(\d)\s*(?:h\.p\.?|hp)(?![a-z])", r"\1hp"),
          (r"(\d)\s*(?:kgs?|kilos?)(?![a-z])", r"\1kg"), (r"(\d)\s*(?:metres?|meters?|mtrs?|m)(?![a-z])", r"\1m"),
          (r"(\d)\s*(tb|va)(?![a-z])", r"\1\2")]
_SUPPLIER_WORDS = {"ind": "industries", "inds": "industries", "ent": "enterprises", "entp": "enterprises",
                   "trd": "traders", "sup": "supplies", "sol": "solutions", "solns": "solutions",
                   "assoc": "associates", "assocs": "associates"}
_LEGAL = r"\bm/s\b\.?|\bmessrs\b\.?|\(?\b(?:pvt|private)\b\.?\)?|\b(?:ltd|limited|llc|inc|co)\b\.?"


def clean_item(name: str) -> str:
    name = name.lower()
    for pattern, replacement in _UNITS:
        name = re.sub(pattern, replacement, name)
    return " ".join(re.findall(r"[a-z0-9.]*[a-z0-9]", name))


def clean_supplier(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", re.sub(_LEGAL, " ", name.lower()))
    return " ".join(_SUPPLIER_WORDS.get(w, w) for w in words)


def spelling_similarity(a: str, b: str) -> float:
    """0 to 1. Ignores word order; also compares without spaces, so 'boxfile' equals 'box file'."""
    return max(fuzz.token_sort_ratio(a, b), fuzz.ratio(a.replace(" ", ""), b.replace(" ", ""))) / 100


def numbers_conflict(a: str, b: str) -> bool:
    """True if both names state sizes or models and none agree: a 32A breaker is never a 63A one."""
    x, y = (set(re.findall(r"\d+(?:\.\d+)?", t)) for t in (a, b))
    return bool(x and y and not x & y)
