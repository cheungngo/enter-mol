import React from "react";

export interface ModelComparisonProps {
  name: string;
  checkpoint: string;
  domain: string;
  license: string;
  trainingCutoff: string;
  evaluationStatus: string;
  provenanceStatus: string;
  reproductionStatus: string;
  independentReviewStatus: string;
  domainCoverageStatus: string;
  limitations: string[];
}

export function ModelComparisonCard(props: ModelComparisonProps) {
  return (
    <article className="rounded-md border border-rule bg-raised p-4">
      <h3 className="border-b border-rule pb-2 font-serif text-lg font-semibold text-ink">
        {props.name} — Registered Model
      </h3>
      <dl className="mt-3 grid grid-cols-2 gap-y-1.5 text-sm">
        <dt className="text-muted">Checkpoint</dt>
        <dd className="font-mono text-xs text-ink">{props.checkpoint}</dd>
        <dt className="text-muted">Scientific domain</dt>
        <dd className="text-ink">{props.domain}</dd>
        <dt className="text-muted">License</dt>
        <dd className="font-mono text-xs text-ink">{props.license}</dd>
        <dt className="text-muted">Training cutoff</dt>
        <dd className="font-mono text-xs text-ink">{props.trainingCutoff}</dd>
        <dt className="text-muted">Evaluation status</dt>
        <dd className="text-ink">{props.evaluationStatus}</dd>
      </dl>
      <div className="mt-3 border-t border-rule pt-2">
        <div className="font-mono text-xs uppercase text-muted">Evidence Vector</div>
        <dl className="mt-1.5 grid grid-cols-2 gap-y-1 text-xs">
          <dt className="text-muted">Provenance</dt>
          <dd className="text-ink">{props.provenanceStatus}</dd>
          <dt className="text-muted">Reproduction</dt>
          <dd className="text-ink">{props.reproductionStatus}</dd>
          <dt className="text-muted">Independent review</dt>
          <dd className="text-ink">{props.independentReviewStatus}</dd>
          <dt className="text-muted">Domain coverage</dt>
          <dd className="text-ink">{props.domainCoverageStatus}</dd>
        </dl>
      </div>
      <div className="mt-3 border-t border-rule pt-2">
        <div className="font-mono text-xs uppercase text-muted">Explicit Limitations</div>
        <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-ink">
          {props.limitations.map((lim, idx) => (
            <li key={idx}>{lim}</li>
          ))}
        </ul>
      </div>
    </article>
  );
}
