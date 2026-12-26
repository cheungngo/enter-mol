import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/runs" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Immutable Provenance & Run Manifests</h1>
        <p className="mt-2 text-sm text-muted">Content-addressed input digests, environment hashes, random seeds, and reproducibility audit status.</p>
      </main>
    </div>
  );
}
