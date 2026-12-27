import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/credibility" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Context-of-Use Credibility & Versioned Regulatory Reference Ledger (CLRE)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Non-compensatory readiness predicate (EQ-0115) referencing FDA Jan 2025 DRAFT guidance and European Commission revised Dec 2027 / Aug 2028 high-risk dates without claiming regulatory approval (SEP-038, SEP-039).
        </p>
      </main>
    </div>
  );
}
