import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/clinical" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M31–M35
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Clinical Evidence</h1>
          <p className="mt-2 text-sm text-muted">Translational exposure bridges, surrogate vs hard clinical outcome separation (SEP-077), FTO legal boundary (SEP-078) & cluster study power.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
