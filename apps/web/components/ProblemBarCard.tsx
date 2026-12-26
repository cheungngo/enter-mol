import React from "react";

export interface ProblemBarView {
  label: string;
  segments: Array<"FILLED" | "MUTED" | "EMPTY">;
}

export function ProblemBarCard({
  id,
  title,
  question,
  bars,
}: {
  id: string;
  title: string;
  question: string;
  bars: ProblemBarView[];
}) {
  return (
    <article className="rounded-md border border-rule bg-raised p-4">
      <div className="font-mono text-xs text-muted">{id} · Terminal bar locked EMPTY</div>
      <h3 className="mt-1 font-serif text-lg font-semibold text-ink">{title}</h3>
      <p className="mt-1 text-sm text-muted">{question}</p>
      <div className="mt-3 space-y-2">
        {bars.map((bar) => (
          <div key={bar.label}>
            <div className="text-xs font-medium text-ink">{bar.label}</div>
            <div className="mt-1 flex gap-1.5">
              {bar.segments.map((seg, i) => (
                <span
                  key={i}
                  title={seg}
                  className={`h-2.5 flex-1 rounded-sm border border-rule ${
                    seg === "FILLED"
                      ? "bg-accent"
                      : seg === "MUTED"
                      ? "bg-stone-300"
                      : "bg-paper"
                  }`}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
    </article>
  );
}
