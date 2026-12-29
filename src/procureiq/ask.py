"""Answer questions about purchasing that are asked in plain language.

Clear words such as "how many" decide what is asked for, and a small sentence model decides when there are none. Names and
dates are matched with the records, and reports.py does the arithmetic. A question with a word that is not understood is refused, because leaving the word out would give a
confident answer to a different question.
"""
import re
from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd
from rapidfuzz import fuzz

from . import reports

MIN_MEANING = 0.45  # how like a known kind of question it must be, from 0 to 1. Tuned on datasets/questions.csv
TYPO = 84           # how alike a misspelled name must be, out of 100
MIN_LEAD = 0.03     # how much closer it must be than the next kind
# Clear words, which count for more than the model
COUNT, WORTH = r"\b(how many|number of|count( of)?|how often|how many times|most often)\b", r"\b(how much|value|worth|amount|total|cost|money|sum)\b"
AVERAGE, TIME = r"\b(average|typical(ly)?|mean|usual(ly)?|normal(ly)?|per (purchase )?order)\b", r"\b(how long|how quick\w*|how fast|days?|time|deliver\w*|fastest|slowest|quickest|longest)\b"
TROUBLES = "problems?|issues?|errors?|mistakes?|exceptions?"
TROUBLE = rf"\b({TROUBLES}|failed|wrong)\b"
SPENT = r"\b(how much|spen[dt]\w*|expenditures?|expenses?)\b"
COUNTED = r"\b(how many|number of|count of) ((the|all|our|purchase|X|placed|different) )*"  # what comes next is what must be counted
ORDERS = rf"{COUNTED}(orders?|purchases?|times)\b|\b(orders?|purchases?) (count|number)s?\b|\bcount (the |all |our |X )*(orders?|purchases?)\b|\b(how|most|least) often\b"
OTHER = r"\b(receiv\w*|receipts?|deliver\w*|arriv\w*|invoic\w*|bill(s|ed)|quot\w+|request\w*|sav(e|ed|ings?)|prices?|items?)\b"  # not what the figures of orders show
TAKES = r"\b(tak(e|es|en|ing)|took|long(est)?|quick\w*|fast\w*|slow\w*|between|from|until|till|process|deliver\w*|order\w*|receiv\w*|invoic\w*|wait\w*)\b"
MEASURES = {  # what the model chooses from, with ways to ask. X stands for a name from the records
    "value": ["how much did we spend", "total spending", "what did X spend on X", "how much money did we pay X", "what did we buy from X",
              "value of the orders", "total value of orders placed", "worth of the orders", "show me our biggest suppliers", "spending by department", "cost of all purchases", "which supplier got the most money",
              "compare the spending of X and X", "what did we order", "which category do we buy the most", "expenditure on X"],
    "orders": ["how many orders were placed", "number of purchase orders", "count of orders", "how many times did we order from X", "which department placed the most orders",
               "how many purchases did X make", "how often do we buy X", "orders per month"],
    "average": ["average order value", "what is the average order size", "how big is a typical order", "how much does an order cost on average", "mean value of an order"]}
KINDS = {  # ways to name each problem
    "split_order": r"split(s|ting)?( (the |their |its )?orders?| up)?( to (avoid|stay under|get around|escape) (the |an )?(approval )?limits?)?",
    "duplicate_invoice": r"(sent|billed|invoiced|charged|submitted|received) twice|duplicated?s?|double[- ]?(billed|invoiced|charged)|repeat(ed)?( invoices?)?",
    "missing_goods_receipt": r"(without|no|missing|lacking|before)( an?y?| the)? (goods? receipts?|goods? recorded|goods|receipts?|grns?|deliver(y|ies))",
    "missing_approval": r"(without|no|missing|lacking|never got)( an?y?)? (approvals?)|(not|never|were ?n.t|was ?n.t) approved|unapproved",
    "late_approval": r"late approvals?|approv(ed|als?) (too )?late|approv(ed|als?) after( the)? (order(ing|s)?|purchase)|late approved",
    "self_approval": r"self[- ]?approv(ed|als?)|approv(ed?|ing) (their|his|her) own( purchases?| requests?| orders?)?|own (requests?|purchases?|orders?)( approved)?|"
                     r"approved by (the |their )?(same )?(requesters?|person who (requested|asked for|ordered)( (it|them))?)( (himself|herself|themselves|themself))?",
    "approval_over_limit": r"(approv(ed|als?) )?(went |go |goes |were |was )?(over|above|beyond|exceed(ed|ing|s)?|higher than)( the| their| an?)?( approver.?s| person.?s| approval)? (approval )?limits?",
    "po_after_invoice": r"(created|placed|dated|made|issued|raised|came)?\s*after( the| their| an?)? invoices?( date)?|(invoices? (dated |came |received )?before( the| their| an?)? (purchase )?orders?)",
    "price_mismatch": r"(at |with )?(an? |the )?(different|wrong|higher|changed|incorrect) prices?|price (mismatch(es)?|differences?|changes?)|overcharged",
    "quantity_mismatch": r"(invoiced |billed )?(for )?more than( was| were| we)? received|quantity (mismatch(es)?|differences?)|(wrong|different) quantit(y|ies)",
    "invoice_total_error": r"(do ?n.t|does ?n.t|did ?n.t|do not|does not|did not|not) add(ing)? up|(wrong|incorrect) (totals?|sums?)|total errors?|(arithmetic|calculation|math) (errors?|mistakes?)",
    "unjustified_supplier": r"(with )?(no|without|missing)( an?y?)? (reasons?|justification)( given)?|unjustified( suppliers?)?"}
LOWEST = (r"(by )?((not|always|instead of|if we had|had we) )*((taking|choosing|using|picking|taken|chosen|used|picked|accepting|accepted) )?"
          r"((above|over|more than|compared to|than|with|from|beyond) )?(the )?(lowest|cheapest)( (quotations?|quotes?|prices?|offers?|bids?|ones?|suppliers?))")
ALIASES = {  # other words for a department or category. Used only if the records have it
    "Administration": "admin|administrative", "Operations": "ops|operation", "IT": "information technology", "Marketing": "", "Maintenance": "", "Finance": "accounts department",
    "Office supplies": "stationery|stationary|office items|office stuff|office materials?", "Safety gear": "safety equipment|safety items|safety|ppe|protective (gear|equipment)",
    "Machinery parts": "spare parts|machine parts|machinery|machines", "IT equipment": "computers?|computer equipment|it hardware|it items|hardware",
    "Electrical": "electricals?|electric items", "Packaging": "packing|packaging materials?", "Furniture": "furnitures", "Printing": ""}
GROUPS = {"supplier": "suppliers?|vendors?|sellers?|company|companies|firms?", "department": "departments?|teams?|depts?", "category": "categor(y|ies)",
          "month": "months?|monthly", "problem": "(types?|kinds?|sorts?)( of (problems?|issues?|errors?))?"}
MOST = "most|highest|biggest|largest|top|greatest|slowest|longest|best paid|maximum|main"
LEAST = "least|lowest|smallest|fewest|fastest|quickest|shortest|minimum"
NUMBERS = {w: n for n, w in enumerate("one two three four five six seven eight nine ten".split(), 1)}
UNDERSTOOD = set("""a an the of on in at to by for from with per each every all any and or our us we i my me you your is are was were be been do does did done have has had having
    how much many what which who whom it its this that these those there their they them as so far overall total totals totalling sum amount amounts
    please can could would tell show give list display find get see let know want need question answer report reports figure figures number numbers count counts counted
    money rupees rs pkr value values worth spend spends spent spending spendings expenditure expenditures expense expenses pay pays paid paying payment payments cost costs costing price prices
    buy buys bought buying purchase purchases purchased purchasing order orders ordered ordering place places placed placing make makes made request requests requested requesting
    invoice invoices invoiced bill bills billed quotation quotations quote quotes goods items item things stuff products material materials equipment
    problem problems issue issues error errors mistake mistakes exception exceptions check checks failed fail found wrong
    average averages mean typical typically usual usually normal normally size big large small long quick quickly fast slow time times take takes taken took taking day days duration
    deliver delivers delivered delivery deliveries receive received receives receipt receiving ordering delivering case cases arrive arrives arrived until till between after before wait waiting process
    supplier suppliers vendor vendors department departments category categories month months monthly type types kind kinds team teams company company's
    extra additional save saved saving savings compare comparison versus vs often got gets go goes went going used use uses using come comes came happen happened occur occurred
    someone people anyone one ones breakdown break down split across ranked ranking rank order's again same altogether only just also most least highest lowest biggest largest
    slowest fastest top bottom worth across during within over""".split()) - {"over", "split", "before", "after", "between", "within"}
MONTHS = {m: n for n, names in enumerate("january jan|february feb|march mar|april apr|may|june jun|july jul|august aug|september sept sep|october oct|november nov|december dec".split("|"), 1) for m in names.split()}


ONLY = "I can count orders, and purchases with a problem, but nothing else."


class NotUnderstood(Exception):
    """The message is written for the person who asked."""


@dataclass(frozen=True)
class Asked:
    """What a question means. Every part is shown with the answer, so that a wrong reading can be seen."""
    measure: str
    departments: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    suppliers: tuple[str, ...] = ()
    start: date | None = None
    end: date | None = None
    problem: str | None = None
    step: str | None = None
    group: str | None = None
    top: int | None = None
    least: bool = False


@dataclass(frozen=True)
class Known:
    """What the records contain."""
    departments: list[str]
    categories: list[str]
    suppliers: list[str]
    last: date  # of the newest order

    @classmethod
    def of(cls, orders: pd.DataFrame) -> "Known":
        return cls(*(sorted(orders[c].unique()) for c in ("department", "category", "supplier")), orders.ordered.max().date())


@dataclass
class Answer:
    text: str
    table: pd.DataFrame = field(default_factory=pd.DataFrame)  # name and value, if there is more than one
    unit: str = ""


class Asker:
    def __init__(self, encoder):
        self._encoder = encoder
        self._names = [m for m, ways in MEASURES.items() for _ in ways]
        self._vectors = encoder([w for ways in MEASURES.values() for w in ways])

    def scores(self, text: str) -> dict[str, float]:
        """How close the text is in meaning to the examples of each kind of question."""
        scores = (self._encoder([text]) @ self._vectors.T)[0].tolist()
        best = {}
        for name in MEASURES:
            closest = sorted((s for n, s in zip(self._names, scores) if n == name), reverse=True)[:2]
            best[name] = 0.7 * closest[0] + 0.3 * closest[1]
        return best

    def decide(self, text: str) -> str:
        """What is asked for. Clear words such as "how many" limit the choice, and the model decides the rest."""
        def says(pattern):
            return re.search(pattern, text, re.IGNORECASE)

        if says(COUNTED) and not says(ORDERS) and not says(rf"{COUNTED}(days?|{TROUBLES})\b"):
            raise NotUnderstood(ONLY)
        if says(TIME) and not says(r"\btimes\b") and not says(ORDERS):
            if says(TAKES):
                return "days"
            raise NotUnderstood("I am not sure which time you mean. Try “how long does delivery take”.")
        if says(TROUBLE):
            return "problems"
        if says(OTHER):
            raise NotUnderstood("I can add up, count and average the orders that were placed. I cannot do that for what was requested, received or invoiced.")
        if says(AVERAGE):
            return "average"
        if says(COUNT):
            return "orders"
        if says(SPENT):
            return "value"
        scores = sorted(((score, name) for name, score in self.scores(text).items()), reverse=True)
        if scores[0][0] < MIN_MEANING or scores[0][0] - scores[1][0] < MIN_LEAD:
            raise NotUnderstood("I am not sure what you are asking for. Try starting with “how much” or “how many”.")
        return scores[0][1]

    def understand(self, question: str, known: Known, today: date | None = None) -> Asked:
        text = " " + re.sub(r"\s+", " ", re.sub(r"[?!;\"“”]|,(?!\d)|\.(?!\d)", " ", question.replace("’", "'"))).strip()[:300] + " "
        if not text.strip():
            raise NotUnderstood("Type a question first.")
        text, start, end = _dates(text, today or date.today(), known.last)
        text, suppliers = _suppliers(text, known.suppliers)
        text, categories = _names(text, known.categories)
        text, departments = _names(text, known.departments)
        problem, rest = None, text
        rest, lowest = re.subn(rf"\b{LOWEST}\b", " Lowestquote ", rest, flags=re.IGNORECASE)
        for name, pattern in KINDS.items():
            changed, count = re.subn(rf"(?<![\w']){pattern}(?!\w)", " Kindofproblem ", rest, flags=re.IGNORECASE)
            if count and problem is None:
                problem, rest = name, changed
            elif count:
                raise NotUnderstood("I can look at one kind of problem at a time.")
        if re.search(TIME, rest, re.IGNORECASE):  # one step after another
            rest = re.sub(r"\bafter (an? |the |we )?(?=(request|order|goods|deliver|receiv)\w*\b)", " ", rest, flags=re.IGNORECASE)
        if pronoun := re.search(r"\b(?:on|with|from|of|to|in|by|for|about) (it|them|this|that|these|those)\s*$", rest, re.IGNORECASE):
            raise NotUnderstood(f"Each question is read on its own, so please name what you mean by “{pronoun[1]}”.")
        rest = re.sub(r"\bcases? where\b", " ", rest, flags=re.IGNORECASE)
        if lowest:  # these words have a clear meaning only here
            rest = re.sub(r"\b(los(e|t|ing)|wast(e|ed|ing)|overpa(y|id|ying))\b", " ", rest, flags=re.IGNORECASE)
        rest, group, top, least = _grouping(rest)
        unknown = [w for w in re.findall(r"[\w'-]+", rest) if w not in ("X", "Lowestquote", "Kindofproblem") and not _understood(w)]
        if unknown:
            raise NotUnderstood(f"I do not know what “{unknown[0]}” means here, so I would rather not guess.")
        plain = re.sub(r"\s+", " ", text.replace("Lowestquote", "the lowest quotation")).strip()
        worth = re.search(WORTH, rest, re.IGNORECASE) and not re.search(COUNT, rest, re.IGNORECASE)
        if problem == "duplicate_invoice" and worth:
            measure, problem = "repeats", None
        elif problem and worth:
            raise NotUnderstood("I can count the purchases with that problem, but not put a value on them.")
        elif problem:
            measure = "problems"
        elif lowest:
            measure = "extra"
        else:
            measure = self.decide(plain)
        if measure in ("extra", "repeats", "days", "value", "orders", "average") and group == "problem":
            group = None
        if group is None:  # several names side by side are a comparison
            group = next((g for g, names in (("department", departments), ("category", categories), ("supplier", suppliers)) if len(names) > 1), None)
        if top and group is None:
            raise NotUnderstood("Say what to compare, for example suppliers, departments, categories or months.")
        if measure == "days" and group == "month":
            raise NotUnderstood("I can compare the time taken by department, category or supplier, but not by month.")
        return Asked(measure, departments, categories, suppliers, start, end, problem, _step(text) if measure == "days" else None, group, top, least)


def _understood(word: str) -> bool:
    word = word.lower().strip("'-")
    word = re.sub(r"'s$|s'$", "", word)
    return not word or word in UNDERSTOOD or (len(word) > 5 and any(fuzz.ratio(word, k) >= 88 for k in UNDERSTOOD if len(k) > 5))


def _names(text, names):
    """Find departments or categories, also under another name or with a typing mistake. Returns (text with X, names)."""
    found = []
    after = r"(?: (?:departments?|dept|teams?|category|categories|items|products|things|goods)\b)?"
    for name in sorted(names, key=len, reverse=True):
        ways = "|".join([re.escape(name), *filter(None, [ALIASES.get(name)])])
        if name == "IT":  # the pronoun is written the same way
            ways = r"information technology|(?-i:IT)|(?<=\bby )it|(?<=\bfor )it(?= |$)|(?<=\bdid )it(?= (?:spend|order|buy|pay|place|purchase))|it(?= (?:department|dept|team))"
        text, count = re.subn(rf"(?<![\w-])(?:the )?(?:{ways})(?![\w-]){after}", " X ", text, flags=re.IGNORECASE)
        if count:
            found.append(name)
    words = [(m[0], m.span()) for m in re.finditer(r"[\w-]+", text)]
    for size in (2, 1):
        for k in range(len(words) - size + 1):
            part = " ".join(w for w, _ in words[k:k + size])
            if len(part) < 6 or "X" in part.split() or (size == 1 and part.lower() in UNDERSTOOD):
                continue
            close = [n for n in names if len(n) > 5 and fuzz.ratio(part.lower(), n.lower()) >= TYPO]
            if len(close) == 1:
                rest, more = _names(text[:words[k][1][0]] + " X " + text[words[k + size - 1][1][1]:], names)
                return rest, tuple(sorted({*found, close[0], *more}))
    return text, tuple(sorted(found))


def _suppliers(text, names):
    found = []
    for name in sorted(names, key=len, reverse=True):
        text, count = re.subn(rf"(?<!\w){re.escape(name)}(?:'s)?(?!\w)", " X ", text, flags=re.IGNORECASE)
        found += [name] * bool(count)
    words = [(m[0], m.span()) for m in re.finditer(r"[\w-]+", text)]
    for k in range(len(words) - 1):  # a typing mistake in a name of two words
        part = f"{words[k][0]} {words[k + 1][0]}"
        close = sorted(((fuzz.ratio(part.lower(), n.lower()), n) for n in names), reverse=True)[:2]
        if close and close[0][0] >= 90 and (len(close) < 2 or close[1][0] < close[0][0]):
            rest, more = _suppliers(text[:words[k][1][0]] + " X " + text[words[k + 1][1][1]:], names)
            return rest, tuple(sorted({*found, close[0][1], *more}))
    first = {}
    for n in names:
        first.setdefault(n.split()[0].lower(), []).append(n)
    for word, _ in words:
        if len(word) > 3 and word.lower() in first and word.lower() not in UNDERSTOOD:
            options = first[word.lower()]
            raise NotUnderstood(f"Which supplier do you mean: {', '.join(options)}?" if len(options) > 1 else f"Do you mean {options[0]}? Please use the full name.")
    return text, tuple(sorted(found))


def _grouping(text):
    """Returns (text without these words, what to group by, how many to show, whether the smallest are wanted)."""
    number = r"(\d{1,2}|" + "|".join(NUMBERS) + ")"
    most, least = re.search(rf"\b({MOST})\b", text, re.IGNORECASE), re.search(rf"\b({LEAST})\b", text, re.IGNORECASE)
    group = plural = None
    for name, words in GROUPS.items():
        m = re.search(rf"\b(?:{words})\b", text, re.IGNORECASE)
        if not m:
            continue
        before = text[:m.start()].lower()
        asked = most or least or name in ("month", "problem") or re.search(r"\b(by|per|each|every|which|what|across|compare|list|rank(ed|ing)?|who)\b[^,]*$", before)
        if asked and (group is None or re.search(r"\b(by|per|each|every|which|what|top|who)( \w+)? $", before)):
            group, plural = name, re.search(r"(s|ies)$", m[0].lower()) is not None
    if (most or least) and not group:
        raise NotUnderstood("Say what to compare, for example suppliers, departments, categories or months.")
    top = None
    if group and (most or least):
        count = re.search(rf"\b(?:{MOST}|{LEAST}) {number}\b|\b{number} (?:{MOST}|{LEAST}|{GROUPS[group]})\b", text, re.IGNORECASE)
        if count:
            word = next(g for g in count.groups() if g and (g.isdigit() or g.lower() in NUMBERS)).lower()
            top = max(1, int(word) if word.isdigit() else NUMBERS[word])
            text = re.sub(rf"\b{word}\b", " ", text, count=1, flags=re.IGNORECASE)
        else:
            top = 5 if plural else 1
    text = re.sub(rf"\b({MOST}|{LEAST})\b", " ", text, flags=re.IGNORECASE)
    if group:
        text = re.sub(rf"\b(?:{GROUPS[group]})\b", " ", text, flags=re.IGNORECASE)
    return text, group, top, bool(least and not most)


def _step(text):
    text = text.lower()
    request, goods, invoice = (re.search(p, text) for p in (r"\brequest", r"\b(deliver|goods|receiv|receipt|arriv(?!es after))", r"\binvoic"))
    if request and (goods or invoice):
        return None  # more than one step, so show them all
    if invoice:
        return "Goods received to invoice"
    if goods:
        return "Order to goods received"
    return "Request to order" if request or "order" in text else None


# Dates

def _dates(text, today, last):
    """Find the period. Returns (text without it, first day, last day)."""
    found = []  # (start, end, span, year was given)
    month = "|".join(sorted(MONTHS, key=len, reverse=True))

    def year_of(m, day=1):
        """The latest year in which that month has orders."""
        return last.year if (m, 1) <= (last.month, 1) else last.year - 1

    def add(pattern, make, flags=re.IGNORECASE):
        for m in re.finditer(rf"(?<![\w/-])(?:{pattern})(?![\w/-])", text, flags):
            if not any(a < m.end() and m.start() < b for _, _, (a, b), _ in found):
                try:
                    start, end, *given = make(m)
                except ValueError:
                    raise NotUnderstood(f"“{m[0].strip()}” is not a date.") from None
                found.append((start, end, m.span(), not given))

    def one(day):
        return day, day

    def whole(year, m, count=1):
        end = m + count - 1
        return date(year, m, 1), date(year, end, monthrange(year, end)[1])

    def named(m, day, name, year):
        n = MONTHS[name.lower()]
        return (*one(date(int(year) if year else year_of(n), n, int(day))), *([] if year else [False]))

    add(r"(\d{4})-(\d{1,2})-(\d{1,2})", lambda m: one(date(int(m[1]), int(m[2]), int(m[3]))))
    add(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", lambda m: one(date(int(m[3]), int(m[2]), int(m[1]))))
    add(rf"(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({month})(?: (\d{{4}}))?", lambda m: named(m, m[1], m[2], m[3]))
    add(rf"({month}) (\d{{1,2}})(?:st|nd|rd|th)?(?: (\d{{4}}))?", lambda m: named(m, m[2], m[1], m[3]))
    add(rf"(?:the )?(?:month of )?({month})(?: of)? (\d{{4}})", lambda m: whole(int(m[2]), MONTHS[m[1].lower()]))
    quarters = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
    add(r"(?:the )?(?:last|final) quarter of (\d{4})", lambda m: whole(int(m[1]), 10, 3))
    add(r"(?:the )?(?:q([1-4])|(first|second|third|fourth|1st|2nd|3rd|4th) quarter)(?: of)?(?: (\d{4}))?",
        lambda m: (*whole(int(m[3] or last.year if m[3] else year_of(3 * int(m[1] or quarters[m[2].lower()]) - 2)), 3 * int(m[1] or quarters[m[2].lower()]) - 2, 3), *([] if m[3] else [False])))
    add(r"(?:the )?(first|second) half(?: of)?(?: (\d{4}))", lambda m: whole(int(m[2]), 1 if m[1].lower() == "first" else 7, 6))
    add(r"(?:the )?(?:last|past|previous) (\d{1,3}) (days?|weeks?|months?)", lambda m: (
        today - timedelta(days=int(m[1]) * (7 if m[2].lower().startswith("week") else 1) - 1) if not m[2].lower().startswith("month")
        else (pd.Timestamp(today) - pd.DateOffset(months=int(m[1])) + pd.Timedelta(days=1)).date(), today))
    this = today.replace(day=1)
    before = this - timedelta(days=1)
    quarter = 3 * ((today.month - 1) // 3) + 1
    add(r"(?:the )?(?:last|previous|past) month", lambda m: whole(before.year, before.month))
    add(r"(?:this|the current) month", lambda m: whole(today.year, today.month))
    add(r"(?:the )?(?:last|previous|past) quarter", lambda m: whole(today.year if quarter > 1 else today.year - 1, quarter - 3 if quarter > 1 else 10, 3))
    add(r"(?:this|the current) quarter", lambda m: whole(today.year, quarter, 3))
    add(r"(?:the )?(?:last|previous|past) year", lambda m: whole(today.year - 1, 1, 12))
    add(r"(?:this|the current) year", lambda m: whole(today.year, 1, 12))
    monday = today - timedelta(days=today.weekday())
    add(r"(?:the )?(?:last|previous|past) week", lambda m: (monday - timedelta(days=7), monday - timedelta(days=1)))
    add(r"this week", lambda m: (monday, monday + timedelta(days=6)))
    add(r"today", lambda m: one(today))
    add(r"yesterday", lambda m: one(today - timedelta(days=1)))
    add(r"(?:the )?(?:year )?(20\d\d)", lambda m: whole(int(m[1]), 1, 12))
    # May is also a verb, so it needs a word such as "in" before it, or a capital letter.
    names = "|".join(n for n in sorted(MONTHS, key=len, reverse=True) if n not in ("may", "mar"))
    add(rf"(?:(?i:{names})|(?<=in )(?i:may)|May)", lambda m: (*whole(year_of(MONTHS[m[0].lower()]), MONTHS[m[0].lower()]), False), 0)
    if not found:
        return text, None, None
    found.sort(key=lambda f: f[2])
    if len(found) > 2:
        raise NotUnderstood("I can look at one period at a time.")
    (start, end, (a, b), given), *second = found
    if second:
        start2, end2, (c, d), given2 = second[0]
        link = text[b:c].strip().lower()
        if link not in ("to", "until", "till", "and", "-", "–", "through") or (link == "and" and not re.search(r"\bbetween\s*$", text[:a], re.IGNORECASE)):
            raise NotUnderstood("I can look at one period at a time.")
        if not given and given2:  # from March to May 2025
            start = start.replace(year=start2.year - (start.month > start2.month))
        end, b = end2, d
        if start > end:
            raise NotUnderstood("The first day of the period is after the last.")
        lead = r"\b(between|from|in|during|for|since)\s*$"
        return re.sub(lead, " ", text[:a], flags=re.IGNORECASE) + " " + text[b:], start, end
    lead = re.search(r"\b(since|from|after|before|until|till|up to|in|during|for|on|of|starting|by the end of|within)\s*(the )?\s*$", text[:a], re.IGNORECASE)
    word = lead[1].lower() if lead else ""
    if word in ("since", "from", "starting"):
        end = None
    elif word == "after":
        start, end = end + timedelta(days=1), None
    elif word == "before":
        start, end = None, start - timedelta(days=1)
    elif word in ("until", "till", "up to", "by the end of"):
        start = None
    onwards = re.match(r"\s*(onwards?|and later)\b", text[b:], re.IGNORECASE)
    if onwards:
        end, b = None, b + onwards.end()
    return (text[:lead.start()] if lead else text[:a]) + " " + text[b:], start, end


# Answers

NOUNS = {"value": "ordered, with tax", "orders": "orders", "average": "average order, with tax", "problems": "purchases with a problem",
         "extra": "above the lowest quotations", "repeats": "in invoices that look like repeats", "days": "days"}


def select(asked: Asked, orders: pd.DataFrame) -> pd.DataFrame:
    chosen = reports.choose(orders, asked.start, asked.end)
    for names, column in ((asked.departments, "department"), (asked.categories, "category"), (asked.suppliers, "supplier")):
        if names:
            chosen = chosen[chosen[column].isin(names)]
    return chosen


def answer(asked: Asked, orders: pd.DataFrame, found: pd.DataFrame) -> Answer:
    chosen = select(asked, orders)
    if chosen.empty:
        return Answer(f"No order matches. The records have orders from {_day(orders.ordered.min())} to {_day(orders.ordered.max())}.")
    if asked.problem:
        found = found[found.problem == reports.PROBLEMS[asked.problem]]
    if asked.measure == "days":
        return _time(asked, chosen)
    if asked.group is None:
        return Answer(f"{_show(asked.measure, _figure(asked.measure, chosen, found))} {NOUNS[asked.measure]}")
    if asked.group == "problem":
        rows = reports.by_problem(chosen, found).rename(columns={"purchases": "value"})
    elif asked.group == "month":
        months = chosen.ordered.dt.to_period("M")
        every = pd.period_range(months.min(), months.max(), freq="M")
        rows = pd.DataFrame([dict(name=f"{m:%b %Y}", value=_figure(asked.measure, chosen[months == m], found)) for m in every])
    else:
        rows = pd.DataFrame([dict(name=n, value=_figure(asked.measure, part, found)) for n, part in chosen.groupby(asked.group)])
    return _ranked(asked, rows, lambda v: f"{_show(asked.measure, v)} {NOUNS[asked.measure]}")


def _time(asked, chosen):
    days = pd.DataFrame({step: (chosen[b] - chosen[a]).dt.days for step, (a, b) in reports.STEPS.items()})
    if asked.group:
        step = asked.step or "Request to order"
        rows = days[step].groupby(chosen[asked.group]).median().dropna().rename("value").rename_axis("name").reset_index()
        return _ranked(asked, rows, lambda v: f"usually {v:g} days ({step.lower()})")
    usual = days.median().dropna()
    if asked.step:
        return Answer(f"Usually {usual[asked.step]:g} days ({asked.step.lower()})" if asked.step in usual else "That step has not happened yet for these orders.")
    return Answer("The usual number of days for each step", usual.rename("value").rename_axis("name").reset_index(), "days")


def _ranked(asked, rows, words):
    unit = {"orders": "orders", "problems": "purchases", "days": "days"}.get(asked.measure, "PKR")
    if rows.empty:
        return Answer("Nothing was found for this question.")
    in_order = rows.sort_values(["value", "name"], ascending=[asked.least, True], ignore_index=True)
    rows = rows if asked.group == "month" and not asked.top else in_order
    first = in_order[in_order.value == in_order.value[0]]
    names = " and ".join(first.name) if len(first) < 4 else f"{len(first)} are equal"
    size = f" {'is' if len(first) == 1 else 'are'} the {'smallest' if asked.least else 'largest'}" if asked.top != 1 and len(rows) > 1 and len(first) < 4 else ""
    # For the largest one, the others are shown too, to compare with.
    return Answer(f"{names}{size}: {words(in_order.value[0])}", rows.head(asked.top) if asked.top and asked.top > 1 else rows, unit)


def _figure(measure, chosen, found):
    if measure == "average":
        return round(chosen.total.mean()) if len(chosen) else 0
    totals = reports.summary(chosen, found)
    return totals[{"value": "value", "orders": "orders", "problems": "with_problem", "extra": "above_lowest", "repeats": "sent_twice"}[measure]]


def _show(measure, value) -> str:
    return f"{value:,}" if measure in ("orders", "problems") else f"PKR {value:,}"


def _day(day) -> str:
    return f"{day.day} {day:%b %Y}"


def explain(asked: Asked) -> list[str]:
    """How the question was understood, in words."""
    parts = [{"value": "Spending (orders placed, with tax)", "orders": "Number of orders", "average": "Average order, with tax", "problems": "Purchases with a problem",
              "extra": "Cost above the lowest quotation", "repeats": "Value of invoices that look like repeats", "days": "Usual time taken"}[asked.measure]]
    if asked.problem:
        parts.append(f"Problem: {reports.PROBLEMS[asked.problem]}")
    if asked.step:
        parts.append(asked.step)
    for names in (asked.departments, asked.categories, asked.suppliers):
        parts += [" and ".join(names)] if names else []
    if asked.start and asked.end:
        parts.append(_day(asked.start) if asked.start == asked.end else f"Ordered from {_day(asked.start)} to {_day(asked.end)}")
    elif asked.start or asked.end:
        parts.append(f"Ordered from {_day(asked.start)}" if asked.start else f"Ordered up to {_day(asked.end)}")
    else:
        parts.append("All dates")
    if asked.group:
        some = f"{'smallest' if asked.least else 'largest'} {asked.top}" if asked.top and asked.top > 1 else ("smallest" if asked.least else "largest") if asked.top else ""
        parts.append(f"By {'kind of problem' if asked.group == 'problem' else asked.group}" + (f", {some}" if some else ""))
    return parts


def meaning(asked: Asked | None) -> str:
    """The same as in datasets/questions.csv, for scoring."""
    if asked is None:
        return "refuse"
    step = {"Request to order": "ordered", "Order to goods received": "received", "Goods received to invoice": "invoiced"}.get(asked.step)
    parts = dict(department="|".join(asked.departments), category="|".join(asked.categories), supplier="|".join(asked.suppliers), problem=asked.problem, step=step,
                 group=asked.group, **{"least" if asked.least else "top": asked.top}, **{"from": asked.start, "to": asked.end})
    return ";".join([asked.measure, *sorted(f"{k}={v}" for k, v in parts.items() if v)])


def score(questions: pd.DataFrame, asker: Asker, known: Known, today: date) -> pd.DataFrame:
    """One row for each question, with what was expected and understood."""
    rows = []
    for q in questions.itertuples():
        first, *parts = q.meaning.split(";")
        try:
            got, why = meaning(asker.understand(q.question, known, today)), ""
        except NotUnderstood as problem:
            got, why = "refuse", str(problem)
        expected = ";".join([first, *sorted(parts)])
        rows.append(dict(question=q.question, expected=expected, understood=got, right=got == expected, why=why))
    return pd.DataFrame(rows)
