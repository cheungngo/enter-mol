import React from "react";
import { COMPANION_21_WORKSPACES } from "../lib/workspaces";

const GROUPS = [
  "Core Companion",
  "Molecular & Structural",
  "Exposure, Safety & Genomics",
  "Calculus & Verification",
] as const;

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
                EnterMol <span className="font-mono text-xs text-muted">v0.9.0 · ENTER-MOL-Λ6 · EC-2026 (EMOL04–EMOL09)</span>
              </span>
              <span className="block text-sm text-muted">
                TRACE &amp; Enter Molecular Calculus across 36 scientific modules &amp; 21 Companion workspaces · 100 Separation Rules · Contract-Checked TRACE 2.0 · BAR_INCREMENT = 0
              </span>
            </div>
          </div>
        </div>
        <nav className="flex flex-col gap-2" aria-label="Primary 21-Workspace EnterMol Companion">
          {GROUPS.map((grp) => {
            const items = COMPANION_21_WORKSPACES.filter((w) => w.group === grp);
            return (
              <div key={grp} className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 w-48 font-mono text-[11px] uppercase tracking-wider text-muted">
                  {grp}
                </span>
                {items.map((r) => (
                  <a
                    key={r.href}
                    href={r.href}
                    className={`inline-flex min-h-8 items-center rounded-md border border-rule px-2.5 text-xs ${
                      activePath === r.href
                        ? "bg-accent font-semibold text-white"
                        : "bg-paper text-ink"
                    }`}
                  >
                    {r.name}
                  </a>
                ))}
              </div>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
