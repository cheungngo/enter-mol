from __future__ import annotations

from entermol.core.validation import scan_source_for_traps
from entermol.credibility import summarize_reproducibility_posture
from entermol.registry import ScientificRegistry


def test_ast_guard_catches_defaultdict_zero_where_zero_and_assert() -> None:
    bad_code = """
from collections import defaultdict
def leaky(df, obj):
    assert obj is not None
    counts = defaultdict(int)
    x = getattr(obj, "affinity", 0.0)
    y = df.where(df > 0, 0)
    return counts, x, y
"""
    traps = scan_source_for_traps(bad_code, "synthetic_bad.py")
    rules = {t.rule for t in traps}
    assert "NO_RUNTIME_ASSERT" in rules
    assert "NO_DEFAULTDICT_ZERO" in rules
    assert "NO_SILENT_ZERO_GETATTR" in rules
    assert "NO_WHERE_ZERO_FILL" in rules


def test_reproducibility_separates_author_claims_from_independent_reproductions() -> None:
    reg = ScientificRegistry.load()
    posture = summarize_reproducibility_posture(reg.models["MODEL-BOLTZ-2"], list(reg.claims.values()))
    assert "CLAIM-0002" in posture["independently_reproduced_claims"]
    assert "CLAIM-0001" in posture["pending_or_author_only_claims"]
