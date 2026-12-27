import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/ensembles" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Conformational Ensembles & Dynamics Auditor (Frontier 1)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          CPU-first BioEmu v1 & BioEmu-2 artifact auditing enforcing SEP-011..SEP-015: independent reverse-diffusion samples are distinct from Boltzmann populations and time-ordered MD trajectories.
        </p>
      </main>
    </div>
  );
}
