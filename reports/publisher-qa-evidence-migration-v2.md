# Publisher-QA evidence migration: v1 → v2

Date: 2026-11-19. Explicit user approval: yes.

## Why a migration

The original approval basis (`v1`) pins the publisher QA page to SHA-256
`4ea90b1486ef0cb823e899b36b9c396a9f893b8ad8bf83bdec65a8555d1274cf`.
That exact file is not present on the workstation and could not be recovered. The
live page hashed differently, so the real approval command refused it. No hash was
replaced, no historical manifest or report was edited, and v1 remains refused.

## What v2 is

A separately captured, byte-pinned copy of the same publisher page:

- URL: `https://arxiv.org/html/2110.14168v2`
- Captured: 2026-11-19T17:05:00Z
- Bytes: 127,021
- SHA-256: `3a5b3ca33cf8813e73609e7503a23f5edc0628b5aa9398b8fd0024787ec5a7b3`
- Path: `data/raw/external-permissions-20261012/gsm8k-human-qa-paper-v2.html`

This hash equals the page observed during the earlier audit, so the capture is the
same page version, not a new or edited document. The approval gate still requires
the file to exist on disk with exactly this hash (`checked_file`), and the review
record carries `publication_evidence_version: v2`.

## Scope is unchanged

The v2 basis keeps the same bounded claim: original human-written GSM8K TRAIN
solutions, publisher worker-agreement QA plus exact arithmetic, final-label
linkage, completion and repetition screening. It is **not** fresh individual
review, **not** formal prose-semantics verification, and **not** an endorsement of
unannotated reasoning.

## Consequences for hashes

Because the review record now names v2, the approval id and therefore the approved
dataset hashes differ from the historical v1 values. Historical values remain
recorded in `reports/external-human-pilot.json` and are not reproduced:

| Pool | v1 (historical, not reproduced) | v2 (this approval) |
|---|---|---|
| 768-row TRAIN | `fab6da95…` | `bfa4973c69dd0fe9…` |
| eight-row smoke | `50a47dac…` | `0e2c67b263ffcd72…` |

Paths are separate as well:

- `data/processed/external-human-pilot-v1-approved-v2/`
- `data/processed/external-human-smoke8-v1-v2/`

No v1 output existed locally, so nothing was overwritten. A first v2 attempt that
bound its review path to a staging directory was quarantined under
`data/generated/_quarantine-invalid-v2-approval-20261119/` and is not used.

## Reproduction

```bash
uv run --frozen python scripts/bootstrap_artifacts.py approve \
  --qa-evidence-version v2 \
  --tracked-report reports/external-human-pilot-v2.json
```

The command re-runs source permission checks, exact source/template/EOS binding
and the full approved-pool validation before publishing. Both pools load through
`load_approved_training_inputs` with `quality_approval_basis:
published_human_qa_with_exact_screening` and evidence version `v2`.

## Invariants

- v1's hash, manifest and report stay intact; v1 is refused unless the exact
  archive is restored.
- v2 must be selected explicitly (`--qa-evidence-version v2`); it is never a
  silent fallback.
- The approval remains bounded to at most 1,000 records and excludes TEST
  responses, DEV responses and solver/natural targets.
