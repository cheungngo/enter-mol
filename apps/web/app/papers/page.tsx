import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { EvidenceBadge } from "../../components/EvidenceBadge";

export default function Page() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/papers" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex items-center justify-between">
          <h1 className="font-serif text-2xl font-semibold">Registered Scientific Manuscripts (Pillar P1)</h1>
          <EvidenceBadge kind="REPRODUCED" />
        </div>
        <p className="rounded-md border border-rule bg-raised p-4 text-sm leading-relaxed text-ink">
          20 versioned primary records (PAPER-0001..PAPER-0108) with SHA-256 passage witnesses and hard Boolean scope filters (EQ-0117).
        </p>
      </main>
    </div>
  );
}
