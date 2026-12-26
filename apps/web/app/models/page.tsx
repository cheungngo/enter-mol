import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/models" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Model & 8-Axis License Registry</h1>
        <p className="mt-2 text-sm text-muted">Separate tracking of source code, model weights, training data, and commercial output rights (SEP-009).</p>
      </main>
    </div>
  );
}
