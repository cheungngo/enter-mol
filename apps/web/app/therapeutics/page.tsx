import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/therapeutics" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Therapeutics, ADMET Calibration & Conformal Intervals (Pillar P5)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Separates quantitative ADMET calibration (ECE, Brier, split-conformal intervals) from conversational TxGemma-Chat explanations (SEP-007).
        </p>
      </main>
    </div>
  );
}
