import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/connections" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Typed Scientific Knowledge Graph</h1>
        <p className="mt-2 text-sm text-muted">Green declared prerequisites vs slate lineage, amber separations, red contradictions, and purple Emergence proposals.</p>
      </main>
    </div>
  );
}
