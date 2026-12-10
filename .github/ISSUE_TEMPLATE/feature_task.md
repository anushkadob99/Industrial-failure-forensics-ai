---
name: Feature / Development Task
about: Create an actionable feature or engineering task aligned with docs/implementation_plan.md
title: "[AREA] Short descriptive task title"
labels: ["type:feature", "status:backlog"]
assignees: []
---

## Description
<!-- Explain what needs to be built and why it is needed in the investigation workflow. -->

## Technical Requirements
<!-- List the modules, data contracts, or architectural rules from docs/implementation_plan.md. -->
- 

## Expected Outcome
<!-- Describe the observable behaviour once this task is complete. -->

## Acceptance Criteria
- [ ] 
- [ ] 

## Testing Requirements
<!-- Specify unit, database, ML, integration, or UI smoke tests required. -->
- 

## Metadata
- **Priority:** `priority:critical` | `priority:high` | `priority:medium` | `priority:low`
- **Relevant Milestone:** `M0 - Foundation` | `M1 - Data + ML` | `M2 - Forensic Core` | `M3 - Product Finish` | `M4 - Release`
- **Dependencies:** None / `#ISSUE_NUMBER`

## Definition of Done
- [ ] All acceptance criteria satisfied and manually verified
- [ ] Relevant `pytest` tests added/updated and passing
- [ ] `python -m compileall -q src dashboard tests` passes with zero errors
- [ ] No secrets, `.db` files, raw private CSVs, or binary model artifacts committed
- [ ] Documentation updated if setup or user workflow changed
- [ ] Pull Request reviewed, CI passing, and linked via `Closes #ISSUE_NUMBER`
