# CI triage / repair record

Use unknown or not performed for unavailable fields; do not fabricate links.
This is a report template, not an executable receipt or scoring attestation.

| Field | Evidence |
|---|---|
| Repository / PR | URL and scope |
| Status | unknown / diagnosed / fix-proposed / validation-pending / validation-observed / closed |
| Failed run / attempt / job | Provider URLs, IDs and outcome |
| Provider head SHA | Exact revision |
| Tested checkout SHA | Recorded checkout or merge SHA; explain relationship to head |
| Evidence availability | Artifact names, matching run.json, logs; missing/expired items |
| Failure | Exact test IDs or failing setup step; observed error |
| Diagnosis | Category, source path/line, confidence; facts versus hypothesis |
| Proposed correction | Bounded change and expected effect |
| Repair PR / commit | URL and SHA, or not performed |
| Revalidation run / attempt | URL, SHA and observed outcome |
| Original failure coverage | Test actually ran and passed; skipped/omitted tests and limitations |
| Human disposition | Reviewer decision and reference, or pending |
| Remaining gaps | Unverified hardware, missing evidence, further action |

Do not copy raw credentials, environment dumps or private logs into a PR.
