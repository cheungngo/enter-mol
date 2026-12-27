import React from "react";

export interface TraceCertificateProps {
  claimId?: string;
  hostCompatibility?: string;
  identityPolicy?: string;
  exactL2Bound?: number;
  nominalCoverage?: number;
  observedCoverage?: number;
  unresolvedPremises?: number;
}

export function TraceCertificateCard({
  claimId = "CLAIM-TRACE-EMOL08",
  hostCompatibility = "CONDITIONAL",
  identityPolicy = "MQL_v1_exact_parent_connectivity",
  exactL2Bound = 1.3472,
  nominalCoverage = 0.9,
  observedCoverage = 0.7354,
  unresolvedPremises = 3,
}: TraceCertificateProps) {
  const deficit = Math.max(0, nominalCoverage - observedCoverage);
  return (
    <section className="rounded-md border border-rule bg-raised p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule pb-2">
        <div>
          <span className="font-mono text-xs uppercase tracking-wider text-accent">enter-mol-trace/1.0</span>
          <h3 className="font-serif text-lg font-semibold text-ink">TRACE Scientific Certificate · {claimId}</h3>
        </div>
        <span className="rounded border border-rule bg-paper px-2 py-1 font-mono text-xs text-ink">
          clinical_use: BLOCKED · bar_increment: 0
        </span>
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
        <div className="rounded border border-rule bg-paper p-2.5">
          <div className="font-mono uppercase text-muted">Host &amp; Identity</div>
          <div className="mt-1 font-semibold text-ink">Host: {hostCompatibility}</div>
          <div className="text-muted">Policy: {identityPolicy}</div>
        </div>
        <div className="rounded border border-rule bg-paper p-2.5">
          <div className="font-mono uppercase text-muted">Identifiability (SIE 2.0)</div>
          <div className="mt-1 font-semibold text-ink">Empirical L2 lower bound: {exactL2Bound.toFixed(4)}</div>
          <div className="text-muted">population_guarantee: false</div>
        </div>
        <div className="rounded border border-rule bg-paper p-2.5">
          <div className="font-mono uppercase text-muted">Shift Calibration &amp; Closure</div>
          <div className="mt-1 font-semibold text-ink">
            Observed {observedCoverage.toFixed(4)} vs Nominal {nominalCoverage.toFixed(2)} (Δ = {deficit.toFixed(4)})
          </div>
          <div className="text-muted">Unresolved premises: {unresolvedPremises} · auto_resolution: false</div>
        </div>
      </div>
    </section>
  );
}
