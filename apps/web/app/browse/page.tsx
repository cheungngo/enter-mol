import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/browse" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Browse Registered Evidence</h1>
        <p className="mt-2 text-sm text-muted">Versioned publications, datasets, and passage-level SHA-256 witnesses.</p>
      </main>
    </div>
  );
}
