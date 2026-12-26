import React from "react";
import type { EvidenceClass } from "../lib/api";

const TONE_BY_CLASS: Record<EvidenceClass, string> = {
  MEASURED: "bg-emerald-100 text-emerald-900 border-emerald-300",
  REPRODUCED: "bg-teal-100 text-teal-900 border-teal-300",
  COMPUTED: "bg-sky-100 text-sky-900 border-sky-300",
  AUTHOR_REPORTED: "bg-amber-100 text-amber-900 border-amber-300",
  PREDICTED: "bg-indigo-100 text-indigo-900 border-indigo-300",
  INFERRED: "bg-stone-200 text-stone-800 border-stone-400",
  HYPOTHESIS: "bg-purple-100 text-purple-900 border-purple-300",
  CONTRADICTED: "bg-red-100 text-red-900 border-red-300",
  UNKNOWN: "bg-neutral-200 text-neutral-700 border-neutral-400",
};

export function EvidenceBadge({ kind }: { kind: EvidenceClass }) {
  return (
    <span className={`inline-flex items-center rounded border px-2 py-0.5 font-mono text-xs font-medium ${TONE_BY_CLASS[kind]}`}>
      {kind}
    </span>
  );
}
