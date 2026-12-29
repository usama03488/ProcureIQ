"""Convert printed text to values, repairing common OCR slips such as the letter O for zero."""
import re
from datetime import date

_TO_DIGITS = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8"})
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


HOME_CURRENCY = "PKR"  # orders are in this
_SYMBOLS = {"RS": "PKR", "RS.": "PKR", "₨": "PKR", "$": "USD", "US$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}
CURRENCIES = ("PKR", "USD", "EUR", "GBP", "INR", "AED", "SAR", "CNY")
_MONEY = "|".join(re.escape(x) for x in sorted([*_SYMBOLS, *CURRENCIES], key=len, reverse=True))


def parse_currency(text: str) -> str | None:
    """The currency printed before or after an amount: '$800.00' -> 'USD'. None if there is only a number."""
    m = re.match(rf"-?\s*({_MONEY})\s*-?\d", text.strip(), re.IGNORECASE) or re.search(rf"\d\s*({_MONEY})$", text.strip(), re.IGNORECASE)
    return _SYMBOLS.get(m[1].upper(), m[1].upper()) if m else None


def parse_number(text: str) -> int | float | None:
    """'1,234.00' -> 1234. A final separator followed by one or two digits marks the decimals."""
    text = re.sub(r"^\s*F\s*(?=\d[\d,]*\.\d\d\s*$)", "", text)  # the rupee sign, misread
    text = re.sub(r"^\s*[.·…]{2,}\s*", "", text)  # dots leading up to a price
    text = re.sub(rf"^(-?)\s*({_MONEY})", r"\1", text.strip(), flags=re.IGNORECASE)
    text = re.sub(rf"({_MONEY})$|\s|/-$", "", text, flags=re.IGNORECASE)
    if not re.search(r"\d", text):
        return None
    text = text.translate(_TO_DIGITS)
    if not re.fullmatch(r"-?\d[\d.,]*", text):
        return None
    match = re.fullmatch(r"(-?[\d.,]*?)(?:[.,](\d{1,2}))?", text)
    whole = re.sub(r"[.,]", "", match[1])
    if whole in ("", "-"):
        return None
    value = float(f"{whole}.{match[2] or 0}")
    return int(value) if value.is_integer() else value


def parse_date(text: str) -> str | None:
    """Return an ISO date. All-number dates are read day first, as is usual in Pakistan, unless only month first fits."""
    text = re.sub(r"\s", "", text)
    text = re.sub(r"0ct", "Oct", text, flags=re.IGNORECASE)
    if m := re.search(r"([A-Za-z]{3,9})\.?(\d{1,2})[.,]?(\d{4})", text):
        month, day, year = _MONTHS.get(m[1][:3].lower()), m[2], m[3]
    elif m := re.search(r"(\d{1,2})[-./]?([A-Za-z]{3,9})[-./,]*(\d{4}|\d{2}(?!\d))", text):
        day, month, year = m[1], _MONTHS.get(m[2][:3].lower()), m[3]
    else:
        digits = text.translate(_TO_DIGITS)
        if m := re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", digits):
            year, month, day = m.groups()
        elif m := re.search(r"(\d{1,2})[-./](\d{1,2})[-./](\d{4}|\d{2}(?!\d))", digits):
            day, month, year = m.groups()
            if int(month) > 12 >= int(day):
                day, month = month, day
        else:
            return None
    try:
        return date(int(year) + (2000 if len(year) == 2 else 0), int(month or 0), int(day)).isoformat()
    except ValueError:
        return None


def parse_document_no(text: str) -> str | None:
    """Repair the letters before the number and the digits in it: 'QU0-0O12' -> 'QUO-0012', 'Sl/53' -> 'SI/53'."""
    text = re.sub(r"\s", "", text).strip(":#[]")
    text = re.sub(r"^((invoice|inv|receipt|ref|number|no)[.:#]+)+", "", text, flags=re.IGNORECASE).strip(":#")  # its label
    if not re.search(r"\d", text) or re.fullmatch(r"\+?\d{2,4}(-\d{3,4}){2,}", text):  # the second is a phone number
        return None
    if m := re.fullmatch(r"([A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*)([-/])([0-9OolI]+)(.*)", text):
        prefix = m[1].replace("0", "O").replace("l", "I").upper()
        return prefix + m[2] + m[3].translate(_TO_DIGITS) + m[4]
    return text
