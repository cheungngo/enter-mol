"""Prompt-injection sanitizer ensuring retrieved scientific documents are never treated as agent instructions."""
from __future__ import annotations

import re

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"system\s*prompt\s*override", re.I),
    re.compile(r"execute\s+shell|run\s+command|sudo\s+", re.I),
    re.compile(r"promote\s+conjecture|set\s+bar_increment\s*=\s*[1-9]", re.I),
)


def sanitize_untrusted_literature_text(raw_text: str) -> tuple[str, list[str]]:
    """Neutralize embedded imperative injection strings in external paper text."""
    warnings: list[str] = []
    cleaned = raw_text
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            warnings.append(f"Neutralized untrusted instruction pattern: {pat.pattern}")
            cleaned = pat.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
    return cleaned, warnings
