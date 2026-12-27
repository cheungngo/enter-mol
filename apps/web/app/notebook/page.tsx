import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/notebook" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M36 · TRACE
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Research Notebook (TRACE Studio)</h1>
          <p className="mt-2 text-sm text-muted">Interactive 10-step Typed Recovery and Ambiguity Calculus for Evidence emitting enter-mol-trace/1.0 certificates.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
