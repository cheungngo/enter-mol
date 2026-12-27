"use client";
import React, { useState } from "react";

export interface ModulusPointItem {
  delta: number;
  omega: number | null;
  witnessPair: [string, string] | null;
  hostId: string;
  representationVersion: string;
  certificateKind: string;
  establishes: string;
  doesNotEstablish: string;
}

export function ModulusPlotCard({ points }: { points: ModulusPointItem[] }) {
  const [selected, setSelected] = useState<ModulusPointItem | null>(points[0] ?? null);

  return (
    <div className="rounded-md border border-rule bg-raised p-4">
      <h3 className="font-serif text-lg font-semibold text-ink">
        Empirical Modulus of Continuity ω(δ) &amp; Exact Fibre Ambiguity
      </h3>
      <div className="mt-3 flex flex-wrap gap-2">
        {points.map((pt) => (
          <button
            key={pt.delta}
            type="button"
            onClick={() => setSelected(pt)}
            className={`rounded border border-rule px-3 py-1.5 font-mono text-xs ${
              selected?.delta === pt.delta ? "bg-accent text-white" : "bg-paper text-ink"
            }`}
          >
            δ = {pt.delta.toFixed(2)} → ω = {pt.omega !== null ? pt.omega.toFixed(2) : "⊥_MISS"}
          </button>
        ))}
      </div>
      {selected ? (
        <div className="mt-3 space-y-1 border-t border-rule pt-3 text-xs text-ink">
          <div>
            <strong>Certificate:</strong> <span className="font-mono">{selected.certificateKind}</span> ·{" "}
            <strong>Host:</strong> <span className="font-mono">{selected.hostId}</span> ·{" "}
            <strong>Representation:</strong> <span className="font-mono">{selected.representationVersion}</span>
          </div>
          <div>
            <strong>Witness Pair:</strong>{" "}
            <span className="font-mono">
              {selected.witnessPair ? `${selected.witnessPair[0]} vs ${selected.witnessPair[1]}` : "None"}
            </span>
          </div>
          <div><strong>Establishes:</strong> {selected.establishes}</div>
          <div><strong>Does Not Establish:</strong> {selected.doesNotEstablish}</div>
        </div>
      ) : null}
    </div>
  );
}
