import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/counterexamples" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M36 · EMCE
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">Counterexamples</h1>
          <p className="mt-2 text-sm text-muted">Registered counterexample witnesses refuting 7 canonical universal claims with delta-debugging minimal counterexample subsets.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
