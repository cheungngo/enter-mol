import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/safety" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M19–M22
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Safety Evidence</h1>
          <p className="mt-2 text-sm text-muted">10-family x 6-stratum Safety Evidence Triangulation Tensor (SETT), CYP phenoconversion (SEP-073), CPIC PGx & PS-only FAERS disproportionality.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
