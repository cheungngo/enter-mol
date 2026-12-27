"use client";
import React, { useState } from "react";

export interface EdgeViewItem {
  id: string;
  source: string;
  target: string;
  kind: string;
  rationale: string;
  verified_passage_id?: string | null;
  source_passage_text?: string;
}

const ALL_EDGE_KINDS = [
  "DECLARED_PREREQUISITE",
  "SOURCE_DEPENDENCY",
  "DATASET_DEPENDENCY",
  "MODEL_DEPENDENCY",
  "INDEPENDENT_REPRODUCTION",
  "SEPARATION",
  "CONTRADICTION",
  "CONDITIONAL_BRIDGE",
  "EMERGENCE_PROPOSAL",
  "COUNTEREXAMPLE",
  "SUPERSEDES",
  "SHARED_LINEAGE",
];

export function ConnectionGraphPanel({ edges }: { edges: EdgeViewItem[] }) {
  const [enabledKinds, setEnabledKinds] = useState<string[]>(ALL_EDGE_KINDS);
  const [selectedEdge, setSelectedEdge] = useState<EdgeViewItem | null>(edges[0] ?? null);

  function toggleKind(kind: string) {
    setEnabledKinds((prev) =>
      prev.includes(kind) ? prev.filter((k) => k !== kind) : [...prev, kind]
    );
  }

  const visible = edges.filter((e) => enabledKinds.includes(e.kind));

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap gap-1.5">
        {ALL_EDGE_KINDS.map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => toggleKind(k)}
            className={`rounded border border-rule px-2 py-1 font-mono text-[11px] ${
              enabledKinds.includes(k) ? "bg-accent text-white" : "bg-paper text-muted"
            }`}
          >
            {k}
          </button>
        ))}
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        <div className="space-y-2">
          {visible.map((e) => (
            <button
              key={e.id}
              type="button"
              onClick={() => setSelectedEdge(e)}
              className="block w-full rounded border border-rule bg-raised p-3 text-left text-xs"
            >
              <div className="font-mono font-semibold text-ink">
                {e.source} → {e.target} [{e.kind}]
              </div>
              <div className="mt-1 text-muted">{e.rationale}</div>
            </button>
          ))}
        </div>
        <div className="rounded border border-rule bg-raised p-4 text-xs">
          <div className="font-mono uppercase text-muted">Registered Edge Passage Witness</div>
          {selectedEdge ? (
            <div className="mt-2 space-y-2">
              <div className="font-mono font-semibold text-ink">
                {selectedEdge.id}: {selectedEdge.source} → {selectedEdge.target}
              </div>
              <div>Kind: {selectedEdge.kind} · BAR_INCREMENT = 0</div>
              <div>Passage ID: {selectedEdge.verified_passage_id ?? "Lineage / Structural Metadata"}</div>
              {selectedEdge.source_passage_text ? (
                <blockquote className="border-l-2 border-accent pl-3 italic text-ink">
                  {selectedEdge.source_passage_text}
                </blockquote>
              ) : null}
            </div>
          ) : (
            <p className="mt-2 text-muted">Select an edge to inspect its supporting passage.</p>
          )}
        </div>
      </div>
    </section>
  );
}
