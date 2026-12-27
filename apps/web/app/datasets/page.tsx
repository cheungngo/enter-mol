import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/datasets" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Versioned Molecular, Atomistic & Cellular Datasets</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          12 registered datasets including PoseBusters, TDC-66, OMol25, OMC25, PLINDER, Tahoe-100M, Arc VCC 2025/2026, and ether0-benchmark.
        </p>
      </main>
    </div>
  );
}
