export interface CompanionWorkspaceSpec {
  id: string;
  name: string;
  href: string;
  group: "Core Companion" | "Molecular & Structural" | "Exposure, Safety & Genomics" | "Calculus & Verification";
  enterCalculusCounterpart: string;
  moduleIds: string[];
  summary: string;
}

export const ENTER_CALCULUS_CROSSWALK = [
  { enterCalculus: "Ask", enterMol: "Ask molecular evidence", href: "/ask" },
  { enterCalculus: "Browse", enterMol: "Browse compounds, targets and studies", href: "/browse" },
  { enterCalculus: "Formulas", enterMol: "Browse executable computational chemistry equations (EMC-*)", href: "/formulas" },
  { enterCalculus: "Develop", enterMol: "Develop research hypotheses & TRACE notebooks", href: "/notebook" },
  { enterCalculus: "Plain", enterMol: "Explain scientific results, ADME exposure & safety boundaries", href: "/exposure" },
  { enterCalculus: "Emergence", enterMol: "Explore cross-scale molecular-to-genomic inference", href: "/genomics" },
  { enterCalculus: "Connections", enterMol: "Explore typed mechanistic & evidence dependency graphs", href: "/connections" },
  { enterCalculus: "Problems", enterMol: "Open scientific challenges & counterexamples (BAR_INCREMENT = 0)", href: "/problems" },
  { enterCalculus: "Conjectures", enterMol: "Registered non-promotional molecular hypotheses", href: "/conjectures" },
] as const;

export const COMPANION_21_WORKSPACES: CompanionWorkspaceSpec[] = [
  { id: "WS-01", name: "Ask", href: "/ask", group: "Core Companion", enterCalculusCounterpart: "Ask", moduleIds: ["M36"], summary: "12-mode grounded molecular evidence Q&A with 8-facet Claim Challenge." },
  { id: "WS-02", name: "Molecule Browser", href: "/molecules", group: "Molecular & Structural", enterCalculusCounterpart: "Browse", moduleIds: ["M01"], summary: "Molecular Quotient Lattice (MQL), salt/tautomer/stereo standardization & duplicate audit." },
  { id: "WS-03", name: "Target Browser", href: "/targets", group: "Exposure, Safety & Genomics", enterCalculusCounterpart: "Browse", moduleIds: ["M23"], summary: "Target tractability & 11-package enter-genomics functional genomics profiles." },
  { id: "WS-04", name: "Assay Explorer", href: "/assays", group: "Molecular & Structural", enterCalculusCounterpart: "Browse", moduleIds: ["M07"], summary: "12 distinct bioassay endpoints, 6-state AHA alignment & bipartite connectivity certificates." },
  { id: "WS-05", name: "Chemical Space", href: "/chemspace", group: "Molecular & Structural", enterCalculusCounterpart: "Emergence", moduleIds: ["M02"], summary: "Asymmetric multiscale coverage C_{A->B}(eps), TwoNN intrinsic dimension & scaffold diversity." },
  { id: "WS-06", name: "SAR Explorer", href: "/sar", group: "Molecular & Structural", enterCalculusCounterpart: "Develop", moduleIds: ["M03", "M04", "M05"], summary: "Molecular difference calculus D_{ab}f, nonadditivity Z-scores & ACDE cliff decomposition." },
  { id: "WS-07", name: "Structure Explorer", href: "/structures", group: "Molecular & Structural", enterCalculusCounterpart: "Browse", moduleIds: ["M09"], summary: "Correspondence-verified Kabsch/lDDT alignment witnesses & PoseBusters geometry." },
  { id: "WS-08", name: "Ensemble Explorer", href: "/ensembles", group: "Molecular & Structural", enterCalculusCounterpart: "Emergence", moduleIds: ["M10", "M11", "M12"], summary: "Boltzmann conformers, cryptic pockets & Bhatia-Davis MSQ variance ambiguity bounds." },
  { id: "WS-09", name: "Pharmacology", href: "/pharmacology", group: "Molecular & Structural", enterCalculusCounterpart: "Formulas", moduleIds: ["M06", "M08", "M13"], summary: "4PL Hill response fibres (PRF), interval selectivity (POSC) & Hodge thermodynamic cycles." },
  { id: "WS-10", name: "ADME & Exposure", href: "/exposure", group: "Exposure, Safety & Genomics", enterCalculusCounterpart: "Plain", moduleIds: ["M14", "M15", "M16", "M17", "M18"], summary: "Henderson-Hasselbalch LogD, f_u magnification, NCA, shoelace hysteresis & flip-flop EER." },
  { id: "WS-11", name: "Safety Evidence", href: "/safety", group: "Exposure, Safety & Genomics", enterCalculusCounterpart: "Plain", moduleIds: ["M19", "M20", "M21", "M22"], summary: "10x6 SETT safety tensor, CYP phenoconversion, CPIC PGx & PS-only FAERS disproportionality." },
  { id: "WS-12", name: "Genomic Evidence", href: "/genomics", group: "Exposure, Safety & Genomics", enterCalculusCounterpart: "Emergence", moduleIds: ["M23", "M24"], summary: "GPBC genetic-to-pharmacological bridges keeping genetic support distinct from modulation sign." },
  { id: "WS-13", name: "Clinical Evidence", href: "/clinical", group: "Exposure, Safety & Genomics", enterCalculusCounterpart: "Browse", moduleIds: ["M31", "M32", "M33", "M34", "M35"], summary: "Translational exposure bridges, surrogate vs hard clinical endpoints, FTO disclaimers & study power." },
  { id: "WS-14", name: "Formula Registry", href: "/formulas", group: "Calculus & Verification", enterCalculusCounterpart: "Formulas", moduleIds: ["M36"], summary: "Executable EMC-* equation cards linking LaTeX, live Python callables & does_not_establish bounds." },
  { id: "WS-15", name: "Identifiability", href: "/identifiability", group: "Calculus & Verification", enterCalculusCounterpart: "Formulas", moduleIds: ["M36"], summary: "Loss-specific SIE 2.0 fibre bounds, Pythagorean MRD, 9-rung EMRL & EMAB TV bounds." },
  { id: "WS-16", name: "Counterexamples", href: "/counterexamples", group: "Calculus & Verification", enterCalculusCounterpart: "Problems", moduleIds: ["M36"], summary: "EMCE universal-claim falsification witnesses & delta-debugging minimal counterexample sets." },
  { id: "WS-17", name: "Connections", href: "/connections", group: "Calculus & Verification", enterCalculusCounterpart: "Connections", moduleIds: ["M24", "M36"], summary: "Typed MCG mechanistic composition & lineage-aware MEC 2.0 dependency graph." },
  { id: "WS-18", name: "Benchmark Arena", href: "/benchmarks", group: "Calculus & Verification", enterCalculusCounterpart: "Browse", moduleIds: ["M36"], summary: "Exposure-Graph Leakage 3.0, EMNA workflow noncommutativity & shift-aware conformal deficits." },
  { id: "WS-19", name: "Research Notebook", href: "/notebook", group: "Core Companion", enterCalculusCounterpart: "Develop", moduleIds: ["M36"], summary: "Flagship TRACE 10-step typed recovery & ambiguity certificate studio (enter-mol-trace/1.0)." },
  { id: "WS-20", name: "Problems", href: "/problems", group: "Core Companion", enterCalculusCounterpart: "Problems", moduleIds: ["M36"], summary: "Terminal-bar-locked open scientific challenges (BAR_INCREMENT = 0)." },
  { id: "WS-21", name: "Conjectures", href: "/conjectures", group: "Core Companion", enterCalculusCounterpart: "Conjectures", moduleIds: ["M36"], summary: "Non-promotional molecular & genomic hypotheses (premise_eligible = False)." },
];
