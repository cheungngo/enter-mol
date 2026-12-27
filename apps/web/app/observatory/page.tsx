import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/observatory" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">2025–2026 Molecular Intelligence Research Observatory</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Stratifies experimentally measured, independently reproduced, computationally reproduced, author-reported, and pending-verification claims across all 8 pillars (MVP-010).
        </p>
      </main>
    </div>
  );
}
