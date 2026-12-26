import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/benchmarks" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Benchmark & Observational Fibre Intelligence</h1>
        <p className="mt-2 text-sm text-muted">Multi-endpoint evaluation, scaffold/temporal leakage auditing, and empirical modulus-of-continuity curves.</p>
      </main>
    </div>
  );
}
