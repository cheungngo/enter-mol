import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/structures" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Structure & PoseBusters Workspace</h1>
        <p className="mt-2 text-sm text-muted">Interactive Mol* layers separating experimental crystal coordinates, predicted ipTM/pLDDT confidence, and steric clash audits.</p>
      </main>
    </div>
  );
}
