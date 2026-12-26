import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/hypotheses" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Computational Conjectures & Pilot Formulas</h1>
        <p className="mt-2 text-sm text-muted">Restates held-fixed assumptions, assertions, and explicit refusals. Moving controls recalculates formulas without promoting status.</p>
      </main>
    </div>
  );
}
