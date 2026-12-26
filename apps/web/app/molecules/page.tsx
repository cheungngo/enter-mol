import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/molecules" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Chemical Intelligence Workspace</h1>
        <p className="mt-2 text-sm text-muted">SMILES standardization, Ertl TPSA, Wildman-Crippen cLogP, Murcko scaffolds, and 2D depiction.</p>
      </main>
    </div>
  );
}
