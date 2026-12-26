import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/physics" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Quantum Chemistry & Molecular Physics</h1>
        <p className="mt-2 text-sm text-muted">Boltzmann conformer strain, MLIP vs DFT rank fidelity, 20-40 ns MD drift, and water dG_solv mapping.</p>
      </main>
    </div>
  );
}
