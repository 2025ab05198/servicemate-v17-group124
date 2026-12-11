"""Challenge 2: Mixed-language (Hinglish & Tanglish) detection and normalization."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List


HINGLISH_MARKERS = {
    "mera", "meri", "mere", "kitab", "kitna", "kitni", "hai", "hain", "kar", "karo",
    "kardo", "batao", "bata", "chahiye", "nahi", "haan", "kal", "aaj", "subah",
    "shaam", "bhool", "jao", "yaad", "rakho", "bhai", "kripya", "pehle", "aur",
    "kya", "mein", "se", "ko", "ke", "liya", "liye", "check karo", "cancel kardo",
}

TANGLISH_MARKERS = {
    "enaku", "enna", "irukka", "irukku", "pannunga", "pannu", "sollunga", "venum",
    "vendaam", "naalai", "inru", "marandhuru", "nyabagam", "vachiko", "evlo",
    "kudunga", "paaru", "paarunga", "illa", "aama", "la", "oda", "book irukka",
}

PHRASE_MAP: Dict[str, str] = {
    # Hinglish domain normalization
    "kitab": "book",
    "pustak": "book",
    "fine kitna hai": "check my fines",
    "kitna fine hai": "check my fines",
    "mera fine": "my fines",
    "reserve kar do": "reserve book",
    "reserve kardo": "reserve book",
    "book kar do": "reserve book",
    "cancel kar do": "cancel reservation",
    "cancel kardo": "cancel reservation",
    "available hai kya": "check availability",
    "hai kya": "is it available",
    "bhool jao": "forget",
    "yaad rakho": "remember",
    "mere baare mein kya yaad hai": "what do you remember about me",
    "haan confirm": "yes confirm",
    "haan kardo": "yes confirm",
    # Tanglish domain normalization
    "evlo fine": "check my fines",
    "fine evlo": "check my fines",
    "reserve pannunga": "reserve book",
    "cancel pannunga": "cancel reservation",
    "irukka": "is it available",
    "marandhuru": "forget",
    "nyabagam vachiko": "remember",
    "enna nyabagam irukku": "what do you remember about me",
    "aama confirm": "yes confirm",
}


@dataclass
class LanguageAnalysis:
    detected_lang: str  # "en", "hinglish", "tanglish"
    original_text: str
    normalized_text: str
    matched_markers: List[str]
    resolved_date_hint: str | None = None


def detect_and_normalize(text: str, session_date: str = "2026-11-15") -> LanguageAnalysis:
    lowered = text.lower().strip()
    tokens = set(re.findall(r"[a-z]+", lowered))

    hi_hits = sorted(tokens.intersection(HINGLISH_MARKERS))
    ta_hits = sorted(tokens.intersection(TANGLISH_MARKERS))

    # Phrase-level boost for multi-word markers
    for phrase in ("check karo", "cancel kardo", "reserve kardo", "bhool jao", "yaad rakho"):
        if phrase in lowered and phrase not in hi_hits:
            hi_hits.append(phrase)
    for phrase in ("reserve pannunga", "cancel pannunga", "book irukka", "nyabagam vachiko"):
        if phrase in lowered and phrase not in ta_hits:
            ta_hits.append(phrase)

    if len(hi_hits) >= len(ta_hits) and len(hi_hits) >= 1:
        lang = "hinglish"
        markers = hi_hits
    elif len(ta_hits) >= 1:
        lang = "tanglish"
        markers = ta_hits
    else:
        lang = "en"
        markers = []

    normalized = lowered
    for src, dst in sorted(PHRASE_MAP.items(), key=lambda x: -len(x[0])):
        normalized = re.sub(r"\b" + re.escape(src) + r"\b", dst, normalized)

    # Resolve relative mixed-language date hints deterministically
    base_dt = date.fromisoformat(session_date)
    date_hint = None
    if re.search(r"\b(kal|naalai|tomorrow)\b", lowered):
        date_hint = (base_dt + timedelta(days=1)).isoformat()
    elif re.search(r"\b(aaj|inru|today)\b", lowered):
        date_hint = base_dt.isoformat()

    return LanguageAnalysis(
        detected_lang=lang,
        original_text=text,
        normalized_text=normalized,
        matched_markers=markers,
        resolved_date_hint=date_hint,
    )
