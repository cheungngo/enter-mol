import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/sar" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M03–M05
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">SAR Explorer</h1>
          <p className="mt-2 text-sm text-muted">Molecular Difference Calculus D_{ab}f, covariance-aware Z_nonadd, ACDE cliff cause decomposition & LE/LipE size-bias audit.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
