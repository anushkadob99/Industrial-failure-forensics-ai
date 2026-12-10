---
name: Bug Report
about: Report an unexpected error, data validation bug, or regression
title: "[BUG] Short description of the issue"
labels: ["type:bug", "status:backlog"]
assignees: []
---

## Description
<!-- Describe what went wrong and what you expected to happen instead. -->

## Steps to Reproduce
1. 
2. 
3. 

## Technical Requirements & Root Cause Notes
<!-- Affected files, error traceback, or sensor/CSV condition triggering the bug. -->

## Expected Outcome
<!-- Describe the corrected behaviour. -->

## Acceptance Criteria
- [ ] Bug is reproducible before the fix and verified resolved after the fix
- [ ] Regression test added to prevent reoccurrence
- [ ] Existing test suite passes

## Testing Requirements
- [ ] Add unit or integration test covering the failing case
- [ ] Run `python -m pytest -v`

## Metadata
- **Priority:** `priority:critical` | `priority:high` | `priority:medium` | `priority:low`
- **Relevant Milestone:** 
- **Dependencies:** None / `#ISSUE_NUMBER`

## Definition of Done
- [ ] Acceptance criteria met
- [ ] Regression test passes locally and in CI
- [ ] No unrelated files changed
- [ ] Pull Request linked via `Closes #ISSUE_NUMBER`
