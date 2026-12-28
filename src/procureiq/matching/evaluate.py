"""Score name matching. A wrong automatic match costs more than asking a person, so both are reported."""


def score_matches(matches, truth) -> dict:
    """truth holds the right known name for each match, or '' if it is not a known name."""
    pairs = list(zip(matches, truth))
    known = [(m, t) for m, t in pairs if t]
    accepted = [(m, t) for m, t in pairs if m.accepted]
    right = sum(m.best == t for m, t in accepted)
    return {"names": len(known), "best guess right": sum(m.best == t for m, t in known) / len(known),
            "matched automatically": right / len(known), "wrong automatic matches": len(accepted) - right,
            "unknown names": len(pairs) - len(known),
            "unknown names wrongly matched": sum(not t for _, t in accepted)}


def supplier_variants(name: str) -> list[str]:
    """The ways suppliers commonly write their own name, plus one reading slip."""
    first, last = name.split()
    short = {"Industries": "Ind.", "Enterprises": "Ent.", "Traders": "Trd.", "Supplies": "Sup.",
             "Solutions": "Sol.", "Associates": "Assoc."}[last]
    return [f"M/s {name}", f"{name.upper()} (PVT) LTD", f"{first} {short}", f"{first}{last}",
            f"{first[:2]}{first[3:]} {last}"]
