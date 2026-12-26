"""Scheduled Scientific Observatory job auditing registered claims, contradictions, and open problems."""
from __future__ import annotations

import argparse

from entermol.agents.reporting.observatory import generate_observatory_report
from entermol.registry.publications.loader import ScientificRegistry


def run_observatory_cycle() -> str:
    reg = ScientificRegistry.load()
    reg.verify_integrity()
    return generate_observatory_report(reg, period="2025–2026")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.parse_args()
    report = run_observatory_cycle()
    print(f"Observatory cycle verified ({len(report)} chars generated; BAR_INCREMENT = 0).")
