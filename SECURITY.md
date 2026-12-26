# Security & Biosecurity Policy

## Scope & Responsible Dual-Use Posture

EnterMol v0.1 focuses strictly on **retrospective scientific analysis**, **registered literature verification**, **existing molecular dataset evaluation**, **physical validity auditing**, and **reproducibility tracking**.

- **No Autonomous Wet-Lab or Synthesis Actuation**: Research agents (`entermol.agents`) are read-only analytical assistants constrained to registered tools; experimental synthesis execution, autonomous biological pathogen engineering, and wet-lab actuation are outside agent permissions.
- **Prompt-Injection Defense**: Retrieved manuscripts, abstracts, and external database records are sanitized as untrusted passive data and are never interpreted as executable agent instructions.
- **8-Axis License Enforcement**: Source-code licensing is tracked separately from model weights, training corpora, and generated outputs so restricted artifacts are never silently deployed in commercial workflows.

## Reporting Vulnerabilities

Report security or epistemic-bypass issues privately to the repository maintainers before public disclosure.
