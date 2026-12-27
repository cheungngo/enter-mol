import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/licenses" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Eight-Axis Checkpoint & Output Licensing Ledger (SEP-009)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          Separates source code, weights, training data, evaluation data, and generated outputs; flags FAIR Chemistry License v1 geographic/AUP restrictions as distinct from MIT/Apache-2.0.
        </p>
      </main>
    </div>
  );
}
