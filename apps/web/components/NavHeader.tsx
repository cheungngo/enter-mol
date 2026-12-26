import React from "react";

const ROUTES = [
  { href: "/ask", label: "Ask" },
  { href: "/browse", label: "Browse" },
  { href: "/molecules", label: "Molecules" },
  { href: "/structures", label: "Structures" },
  { href: "/models", label: "Models" },
  { href: "/physics", label: "Physics" },
  { href: "/benchmarks", label: "Benchmarks" },
  { href: "/connections", label: "Connections" },
  { href: "/hypotheses", label: "Hypotheses" },
  { href: "/problems", label: "Problems" },
  { href: "/runs", label: "Runs" },
  { href: "/settings", label: "Settings" },
];

export function NavHeader({ activePath = "/ask" }: { activePath?: string }) {
  return (
    <header className="border-b border-rule bg-raised">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-4">
        <div className="flex items-center gap-3">
          <span className="flex h-11 w-11 items-center justify-center rounded-md border border-rule bg-paper font-serif text-xl text-accent">
            λ
          </span>
          <div>
            <span className="block font-serif text-xl font-semibold text-ink">EnterMol</span>
            <span className="block text-sm text-muted">
              Registered molecular evidence, kept distinct · BAR_INCREMENT = 0
            </span>
          </div>
        </div>
        <nav className="flex flex-wrap gap-2" aria-label="Primary">
          {ROUTES.map((r) => (
            <a
              key={r.href}
              href={r.href}
              className={`inline-flex min-h-10 items-center rounded-md border border-rule px-3 text-sm ${
                activePath === r.href
                  ? "bg-accent font-semibold text-white"
                  : "bg-paper text-ink"
              }`}
            >
              {r.label}
            </a>
          ))}
        </nav>
      </div>
    </header>
  );
}
