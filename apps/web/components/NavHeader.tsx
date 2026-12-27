import React from "react";

const NAV_GROUPS = [
  {
    group: "Research",
    routes: [
      { href: "/ask", label: "Ask" },
      { href: "/browse", label: "Browse" },
      { href: "/papers", label: "Papers" },
      { href: "/models", label: "Models" },
      { href: "/datasets", label: "Datasets" },
    ],
  },
  {
    group: "Molecular Science",
    routes: [
      { href: "/molecules", label: "Molecules" },
      { href: "/structures", label: "Structures" },
      { href: "/ensembles", label: "Ensembles" },
      { href: "/physics", label: "Atomistic Physics" },
      { href: "/therapeutics", label: "Therapeutics" },
      { href: "/cellular", label: "Cellular Evidence" },
    ],
  },
  {
    group: "Verification",
    routes: [
      { href: "/benchmarks", label: "Benchmarks" },
      { href: "/identifiability", label: "Identifiability" },
      { href: "/connections", label: "Connections" },
      { href: "/credibility", label: "Credibility" },
      { href: "/licenses", label: "Licenses" },
    ],
  },
  {
    group: "Scientific Development",
    routes: [
      { href: "/formulas", label: "Formulas" },
      { href: "/problems", label: "Problems" },
      { href: "/conjectures", label: "Conjectures" },
      { href: "/observatory", label: "Observatory" },
      { href: "/settings", label: "Settings" },
    ],
  },
];

export function NavHeader({ activePath = "/ask" }: { activePath?: string }) {
  return (
    <header className="border-b border-rule bg-raised">
      <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-4">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="flex h-11 w-11 items-center justify-center rounded-md border border-rule bg-paper font-serif text-xl text-accent">
              λ
            </span>
            <div>
              <span className="block font-serif text-xl font-semibold text-ink">
                EnterMol <span className="font-mono text-xs text-muted">v0.2.0 · ENTER-MOL-Λ2</span>
              </span>
              <span className="block text-sm text-muted">
                Registered molecular evidence, simulations, ensembles &amp; cellular responses — kept distinct · BAR_INCREMENT = 0
              </span>
            </div>
          </div>
        </div>
        <nav className="flex flex-col gap-2" aria-label="Primary 20-Route Research Workspace">
          {NAV_GROUPS.map((grp) => (
            <div key={grp.group} className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 w-36 font-mono text-[11px] uppercase tracking-wider text-muted">
                {grp.group}
              </span>
              {grp.routes.map((r) => (
                <a
                  key={r.href}
                  href={r.href}
                  className={`inline-flex min-h-8 items-center rounded-md border border-rule px-2.5 text-xs ${
                    activePath === r.href
                      ? "bg-accent font-semibold text-white"
                      : "bg-paper text-ink"
                  }`}
                >
                  {r.label}
                </a>
              ))}
            </div>
          ))}
        </nav>
      </div>
    </header>
  );
}
