import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/conjectures" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Non-Promotional Scientific Conjecture Cards (HYP-0001..HYP-0008)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Interactive mathematical pilot formulas (representation ambiguity, Kendall ranking instability, shared-lineage n_eff, bridge incompleteness) locked at BAR_INCREMENT = 0 (SEP-040).
        </p>
      </main>
    </div>
  );
}
