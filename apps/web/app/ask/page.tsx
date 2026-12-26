import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/ask" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Ask molecular science</h1>
        <p className="mt-2 text-sm text-muted">Questions are answered from the registered manuscripts and benchmarks. A selection is a hard filter, not a ranking boost.</p>
      </main>
    </div>
  );
}
