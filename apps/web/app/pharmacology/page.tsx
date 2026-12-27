import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/pharmacology" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M06, M08, M13
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Pharmacology</h1>
          <p className="mt-2 text-sm text-muted">4PL Hill Pharmacological Response Fibres (PRF), interval selectivity (POSC, SEP-069) & Graph Hodge thermodynamic cycle projection.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
