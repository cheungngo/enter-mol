"use client";
import React, { useState } from "react";
import { fetchClaimChallenge } from "../lib/api";

const FACETS = [
  "evidence",
  "assumptions",
  "counterevidence",
  "dependencies",
  "uncertainty",
  "missing",
  "reproduce",
  "challenge",
] as const;

type FacetKey = (typeof FACETS)[number];

export function ClaimChallengeCard({ defaultClaimId = "CLAIM-0101" }: { defaultClaimId?: string }) {
  const [claimId, setClaimId] = useState(defaultClaimId);
  const [activeFacet, setActiveFacet] = useState<FacetKey>("evidence");
  const [bundle, setBundle] = useState<Record<string, unknown> | null>(null);

  async function handleLoad() {
    try {
      const env = await fetchClaimChallenge(claimId);
      setBundle(env.result ?? env);
    } catch (err) {
      setBundle({ error: `Unable to load ${claimId}: ${String(err)}` });
    }
  }

  return (
    <div className="rounded-md border border-rule bg-raised p-4 text-sm space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-semibold">Claim Challenge Inspector (8-Facet Epistemic Audit · BAR_INCREMENT = 0)</div>
        <div className="flex gap-2">
          <input
            value={claimId}
            onChange={(e) => setClaimId(e.target.value)}
            className="rounded border border-rule bg-paper px-2 py-1 text-xs"
            aria-label="Claim ID"
          />
          <button
            type="button"
            onClick={handleLoad}
            className="rounded bg-accent px-3 py-1 text-xs font-semibold text-white"
          >
            Inspect Claim
          </button>
        </div>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {FACETS.map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => setActiveFacet(f)}
            className={`rounded border border-rule px-2.5 py-1 text-xs capitalize ${
              activeFacet === f ? "bg-accent font-semibold text-white" : "bg-paper text-ink"
            }`}
          >
            [{f}]
          </button>
        ))}
      </div>
      <pre className="overflow-x-auto rounded border border-rule bg-paper p-3 text-xs">
        {bundle ? JSON.stringify(bundle[activeFacet] ?? bundle, null, 2) : "Click 'Inspect Claim' to query /api/v2/claims/{id}/challenge."}
      </pre>
    </div>
  );
}
