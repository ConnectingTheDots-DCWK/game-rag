"""The Elder Scrolls' calendar, as the single line of years game-rag's
`now` and intervals are measured in.

A date is written `3E 433`: an era and a year in it. The eras run one into
the next, so a year counts from the First Era's start: 1E y is y, 2E y is
2920 + y, 3E y is 3816 + y, 4E y is 4249 + y. The Merethic Era counts down
to the First, so ME y is -y. Only this form is read: a date in words
("the four hundred and thirty-third year") is left to a person, because a
wrong year silently changes which document a question is graded against.
"""

import re

# How long each era lasted, in the order they ran: the First Era ended in
# its 2920th year, the Second in its 896th, the Third in its 433rd.
LENGTHS = {1: 2920, 2: 896, 3: 433}
START = {1: 0, 2: 2920, 3: 3816, 4: 4249}
DATE = re.compile(r"\b(?:([1-4])E|(ME)) ?(\d{1,4})\b")
# A range writes its era once: "from 4E 171 to 175".
RANGE = re.compile(r"\b([1-4])E ?(\d{1,4})\s*(?:to|until|through|-|–|—)\s*(\d{1,4})\b")
# The present of the corpus: Skyrim's, 4E 201, where its open intervals end
# when a question needs a moment inside one.
PRESENT = 4249 + 201


def parse(text):
    """The year `text` names, as a whole date and nothing else; None if it
    is not one, or names a year its era did not have."""
    m = DATE.fullmatch((text or "").strip())
    if not m:
        return None
    era, merethic, year = m.group(1), m.group(2), int(m.group(3))
    if merethic:
        return -year if year > 0 else None
    era = int(era)
    if year < 1 or year > LENGTHS.get(era, year):
        return None
    return START[era] + year


def format(year):  # noqa: A001  (the inverse of parse, by name)
    """The date of an absolute `year`, as the corpus writes it."""
    if year <= 0:
        return f"ME {-year}"
    era = max(e for e, s in START.items() if s < year)
    return f"{era}E {year - START[era]}"


def written(year, text):
    """Whether `text` writes the date of `year`, in either spacing, or as
    the end of a range that names its era at the start."""
    text = text or ""
    return (any(parse(m.group(0)) == year for m in DATE.finditer(text)) or
            any(parse(f"{m.group(1)}E {m.group(3)}") == year for m in RANGE.finditer(text)))
