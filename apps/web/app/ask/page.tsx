"use client";
import React, { useState } from "react";
import { NavHeader } from "../../components/NavHeader";
import { ClaimChallengeCard } from "../../components/ClaimChallengeCard";
import { askEnterMol, type ReasoningMode } from "../../lib/api";

const MODES: Array<{ id: ReasoningMode; label: string; hint: string }> = [
  { id: "grounded", label: "Grounded", hint: "Registered evidence & separation rules only" },
  { id: "develop", label: "Develop", hint: "Falsification proposals (BAR_INCREMENT = 0)" },
  { id: "plain", label: "Plain", hint: "Accessible explanation preserving distinctions" },
  { id: "compare", label: "Compare", hint: "ScientificHost & common-cohort comparison" },
  { id: "review", label: "Review", hint: "Identify unsupported cross-layer claims" },
  { id: "audit", label: "Audit", hint: "Deterministic license, cutoff & COU checks" },
  { id: "identify", label: "Identify", hint: "SIE 2.0 loss-matched representation limits" },
  { id: "challenge", label: "Challenge", hint: "Counterexamples, cliffs & contradictions" },
  { id: "calibrate", label: "Calibrate", hint: "Conformal coverage deficit & domain shift" },
  { id: "transport", label: "Transport", hint: "Cross-modal genomic & FAERS boundaries" },
  { id: "reproduce", label: "Reproduce", hint: "H0..H5 execution & R0..R6 verification" },
  { id: "prioritize_evidence", label: "Prioritize Evidence", hint: "Lineage-discounted VOI_c(e) ranking" },
];

export default function AskPage() {
  const [mode, setMode] = useState<ReasoningMode>("calibrate");
  const [question, setQuestion] = useState(
    "Does EMOL03 establish that EnterMol can reliably predict toxicity on unseen molecular scaffolds?"
  );
  const [includePreprints, setIncludePreprints] = useState(true);
  const [answer, setAnswer] = useState<string>(
    "Select one of the twelve EnterMol Companion 4.0 reasoning modes to query registered molecular evidence."
  );

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    try {
      const data = await askEnterMol({
        question,
        mode,
        include_preprints: includePreprints,
      });
      setAnswer(data.answer_markdown);
    } catch (err) {
      setAnswer(`Backend offline in static preview (${String(err)}). Run \`uvicorn entermol.api.main:app\`.`);
    }
  }

  return (
    <div className="min-h-screen bg-paper text-ink">
      <NavHeader activePath="/ask" />
      <main className="mx-auto max-w-5xl space-y-4 px-4 py-6">
        <div className="flex flex-wrap gap-2">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => setMode(m.id)}
              title={m.hint}
              className={`rounded-md border border-rule px-3 py-1.5 text-sm ${
                mode === m.id ? "bg-accent font-semibold text-white" : "bg-raised text-ink"
              }`}
            >
              {m.label}
            </button>
          ))}
          <label className="ml-2 inline-flex items-center gap-2 text-xs text-muted">
            <input
              type="checkbox"
              checked={includePreprints}
              onChange={(e) => setIncludePreprints(e.target.checked)}
            />
            Include preprints (hard Boolean filter)
          </label>
        </div>
        <form onSubmit={handleAsk} className="space-y-3">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="min-h-24 w-full rounded-md border border-rule bg-raised p-3 text-sm"
          />
          <button
            type="submit"
            className="rounded-md bg-accent px-4 py-2 text-sm font-semibold text-white"
          >
            Evaluate in {mode.toUpperCase()} Mode →
          </button>
        </form>
        <section className="whitespace-pre-wrap rounded-md border border-rule bg-raised p-4 text-sm">
          {answer}
        </section>
        <ClaimChallengeCard defaultClaimId="CLAIM-0101" />
      </main>
    </div>
  );
}
