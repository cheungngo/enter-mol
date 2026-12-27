import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/genomics" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M23–M24
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Genomic Evidence</h1>
          <p className="mt-2 text-sm text-muted">Tri-repository bridge across enter-genomics (11 packages) x enter-mol x enter-conjectures with typed MCG edge composition (SEP-075).</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
