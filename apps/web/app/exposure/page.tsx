import React from "react";
import { NavHeader } from "../../components/NavHeader";
import { TraceCertificateCard } from "../../components/TraceCertificateCard";

export default function WorkspacePage() {
  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/exposure" />
      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
        <section className="rounded-md border border-rule bg-raised p-6">
          <span className="font-mono text-xs uppercase tracking-wider text-accent">
            ENTER-MOL-Λ5 · M14–M18
          </span>
          <h1 className="mt-1 font-serif text-2xl font-semibold text-ink">ADME & Exposure</h1>
          <p className="mt-2 text-sm text-muted">pH-dependent LogD, high-binding f_u error magnification, linear-up/log-down NCA, shoelace hysteresis & flip-flop oral Bateman EER fibres.</p>
        </section>
        <TraceCertificateCard />
      </main>
    </div>
  );
}
