import React from "react";
import { NavHeader } from "../../components/NavHeader";

export default function Page() {
  return (
    <div>
      <NavHeader activePath="/problems" />
      <main className="mx-auto max-w-6xl px-4 py-8">
        <h1 className="font-serif text-2xl font-semibold text-ink">Standing Open Problems</h1>
        <p className="mt-2 text-sm text-muted">Filled segments count verified narrower results; muted segments do not count; terminal bars remain EMPTY.</p>
      </main>
    </div>
  );
}
