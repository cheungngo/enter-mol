export type ReasoningMode =
  | "grounded"
  | "develop"
  | "plain"
  | "compare"
  | "review"
  | "audit"
  | "identify"
  | "challenge"
  | "calibrate"
  | "transport"
  | "reproduce"
  | "prioritize_evidence";

export type EvidenceClass =
  | "MEASURED"
  | "COMPUTED"
  | "COMPUTATIONALLY_REPRODUCED"
  | "AUTHOR_REPORTED"
  | "REPRODUCED"
  | "PREDICTED"
  | "GENERATED"
  | "PROPOSED"
  | "INFERRED"
  | "HYPOTHESIS"
  | "CONTRADICTED"
  | "UNRESOLVED"
  | "PENDING_SOURCE_VERIFICATION"
  | "UNKNOWN";

export interface AskPayload {
  question: string;
  mode: ReasoningMode;
  selected_paper_ids?: string[] | null;
  include_preprints?: boolean;
  require_experimental?: boolean;
  require_independent_reproduction?: boolean;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export async function askEnterMol(payload: AskPayload) {
  const res = await fetch(`${API_BASE}/api/v1/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`EnterMol API error: ${res.status}`);
  }
  return res.json();
}

export async function fetchV2Endpoint(path: string) {
  const res = await fetch(`${API_BASE}/api/v2${path}`);
  if (!res.ok) {
    throw new Error(`EnterMol API v2 error (${path}): ${res.status}`);
  }
  return res.json();
}

export async function fetchClaimChallenge(claimId: string) {
  return fetchV2Endpoint(`/claims/${encodeURIComponent(claimId)}/challenge`);
}

export async function fetchOpenProblems() {
  const res = await fetch(`${API_BASE}/api/v1/problems`);
  return res.json();
}

export async function fetchHypotheses() {
  const res = await fetch(`${API_BASE}/api/v1/hypotheses`);
  return res.json();
}
