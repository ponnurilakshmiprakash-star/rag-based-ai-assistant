from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[,'’][A-Za-z0-9]+)*")

STOPWORDS = frozenset(
    """
    a an the and or but if then else of to in on for with as by at from is are was were be been
    being this that these those it its it's you your yours i we us our ours they them their he
    she him his her can could should would will shall may might must do does did done have has
    had having not no yes so such than too very just also about into over under between within
    without which who whom whose what when where why how there here all any both each few more
    most other some only own same s t don now up out off again further once during before after
    above below while because through against upon per via etc e.g i.e
    don't doesn't didn't can't won't isn't aren't wasn't weren't it's i'm we're they're you're
    that's there's what's let's i've we've they've you've i'd you'd we'd they'd i'll you'll
    we'll they'll
    """.split()
)

# Words that are common in PDFs but rarely tell us what a document is about.
GENERIC_DOC_WORDS = frozenset(
    """
    document documents page pages figure figures table tables section sections chapter chapters
    example examples using used use also may can one two three first second third new like
    within however therefore thus moreover include includes including based given shown show
    shows provides provide provided such many much well make made need needs part parts
    """.split()
)


def normalize_word(word: str) -> str:
    return word.lower().strip("'’")


def stem(word: str) -> str:
    """A small, dependency-free stemmer that is good enough for keyword matching."""
    w = normalize_word(word)
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes", "zes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    return w


def tokenize(text: str, *, stem_words: bool = False) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text or ""):
        word = normalize_word(match.group(0))
        if len(word) < 2 or word in STOPWORDS:
            continue
        if word.isdigit() and len(word) == 1:
            continue
        tokens.append(stem(word) if stem_words else word)
    return tokens


def content_terms(text: str) -> set[str]:
    """Return meaningful, lightly stemmed terms from a question or sentence."""
    return {stem(word) for word in tokenize(text)}
