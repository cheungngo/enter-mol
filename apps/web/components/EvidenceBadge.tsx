import React from "react";
import type { EvidenceClass } from "../lib/api";

const STYLE_BY_CLASS: Record<EvidenceClass, { tone: string; icon: string; label: string }> = {
  MEASURED: { tone: "bg-emerald-100 text-emerald-900 border-emerald-300", icon: "◆", label: "MEASURED" },
  REPRODUCED: { tone: "bg-teal-100 text-teal-900 border-teal-300", icon: "✓", label: "INDEPENDENTLY REPRODUCED" },
  COMPUTATIONALLY_REPRODUCED: { tone: "bg-cyan-100 text-cyan-900 border-cyan-300", icon: "⟳", label: "COMPUTATIONALLY REPRODUCED" },
  COMPUTED: { tone: "bg-sky-100 text-sky-900 border-sky-300", icon: "∑", label: "COMPUTED" },
  AUTHOR_REPORTED: { tone: "bg-amber-100 text-amber-900 border-amber-300", icon: "◈", label: "AUTHOR REPORTED" },
  PREDICTED: { tone: "bg-indigo-100 text-indigo-900 border-indigo-300", icon: "△", label: "PREDICTED" },
  GENERATED: { tone: "bg-fuchsia-100 text-fuchsia-900 border-fuchsia-300", icon: "✦", label: "GENERATED" },
  PROPOSED: { tone: "bg-violet-100 text-violet-900 border-violet-300", icon: "◇", label: "PROPOSED" },
  INFERRED: { tone: "bg-stone-200 text-stone-800 border-stone-400", icon: "≈", label: "INFERRED" },
  HYPOTHESIS: { tone: "bg-purple-100 text-purple-900 border-purple-300", icon: "?", label: "CONJECTURE (BAR_INC=0)" },
  CONTRADICTED: { tone: "bg-red-100 text-red-900 border-red-300", icon: "✕", label: "CONTRADICTED" },
  UNRESOLVED: { tone: "bg-orange-100 text-orange-900 border-orange-300", icon: "◌", label: "UNRESOLVED" },
  PENDING_SOURCE_VERIFICATION: { tone: "bg-yellow-100 text-yellow-900 border-yellow-400", icon: "⧖", label: "PENDING VERIFICATION" },
  UNKNOWN: { tone: "bg-neutral-200 text-neutral-700 border-neutral-400", icon: "○", label: "UNKNOWN" },
};

export function EvidenceBadge({ kind }: { kind: EvidenceClass }) {
  const spec = STYLE_BY_CLASS[kind] ?? STYLE_BY_CLASS.UNKNOWN;
  return (
    <span
      role="status"
      aria-label={`Evidence status: ${spec.label}`}
      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-xs font-medium ${spec.tone}`}
    >
      <span aria-hidden="true">{spec.icon}</span>
      <span>{spec.label}</span>
    </span>
  );
}
