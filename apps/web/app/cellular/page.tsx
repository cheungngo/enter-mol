import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/cellular" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Cellular Intelligence & Perturbation Evidence (Pillar P7)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Tracks Tahoe-100M, State, Tahoe-x1, TranscriptFormer, and strictly separates cell-eval (2025) from cell-eval2 (2026 unseen-line 10x Flex CRISPRi; SEP-031).
        </p>
      </main>
    </div>
  );
}
