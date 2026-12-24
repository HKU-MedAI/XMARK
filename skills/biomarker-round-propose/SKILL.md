# XMARK Biomarker Round Proposal

This is the single autonomous LLM stage for one fold-local discovery round. The
task (its survival endpoint, disease, and source/target modalities) is given in `DESIGN_INPUT.task`. Read all four references in
`../shared-references/` before proposing candidates.

## Inputs and tool boundary

The only run input is `DESIGN_INPUT.json`. It contains concise task metadata,
the requested round/count, complete slim fold-local bank feedback, and the
exact phenotype/marker parameters for the primitive-list call. Do not read clinical
tables, case-level labels, prediction rows, outer-test evidence,
final-validation evidence, other folds, historical runs, or files outside this
workspace.

Each historical candidate occupies one line in
`feedback.candidate_results`. Read every row in bounded chunks of at most ten,
retry with smaller chunks if output is truncated, and confirm the complete
history before drafting. Compare mechanism, semantic definition, region, axis
tags, compact status, singleton development metrics, delta versus the
preceding bank, fidelity eligibility/recoverability, and any coverage warning.
Treat singleton strength as evidence about the candidate and bank delta as
evidence about complementarity. An `active` status does not by itself imply a
positive bank delta; strong singleton performance with weak delta suggests
redundancy. Development performance is reported as Harrell's C-index.

Use only these helper commands:

```text
python -m xmark.workflows.agent list_biomarker_primitives --params '<JSON>'
python -m xmark.workflows.agent validate_biomarker_specs --params '{"spec_set":"<PATH>"}'
```

Call `list_biomarker_primitives` first, using
`DESIGN_INPUT.round.primitive_tool_parameters`. It is the authoritative
grammar and vocabulary. Do not call evaluation or statistical tools and do not
emit free-form Python features.

## Hard proposal contract

- Produce exactly `round.n_candidates_required` valid `BiomarkerSpec` objects.
- Every spec name starts with `round.candidate_name_prefix`.
- Every candidate states its hypothesis, biological/spatial axis,
  `expected_bank_increment`, differentiation from the nearest retained
  concept, fidelity risk, and explicit biologically valid readout region(s).
- Declare exactly one primary region by default. The region must follow the
  biomarker's spatial definition: use `tumor_stroma_interface`,
  `infiltrating_edge`, or `tumor_core` when the hypothesis is region-local,
  and use `whole_slide` only for a genuinely global biomarker or when no
  focused region is implied. Never add `whole_slide` as a generic insurance
  or reference region.
- A spec may declare two regions only when its hypothesis explicitly depends
  on a cross-region comparison or on one mechanism spanning two distinct
  compartments. Three or more regions are forbidden. For a two-region
  candidate the `region_rationale` must explain why one region is
  insufficient.
- Prefer morphology-recoverable habitat fields, low-order proximity/mixing,
  stabilized object counts/sizes, topology, and immune/tumor architecture.
- Avoid direct variants of failed or saturated bank concepts: respond to
  failure or saturation by changing mechanism, lineage, compartment, or scale,
  not by cosmetic variants. Explore at least one grammar-supported,
  underrepresented mechanism when possible.
- At most one candidate is a sparse marker-conditioned high-order construct.
- Under `agent_declared`, choose one to four unique preregistered statistics
  per spec from the aggregation policy, always including `mean`; all declared
  statistics are deployed. Do not use outcome performance to choose regions or
  statistics.

## Workflow

1. Read `DESIGN_INPUT.json` and the four shared references.
2. Call `list_biomarker_primitives` first.
3. Draft exactly the requested number of differentiated candidates.
4. Write the spec set to
   `BIOMARKER_SPECS/round_<NNN>_candidates.json`.
5. Call `validate_biomarker_specs` on that file.
6. If validation fails, repair or replace invalid candidates and call the
   validator again in this same agent session. Continue until exactly the
   requested number pass; do not silently finish with fewer candidates.
7. Write the remaining required artifacts and finish only after a successful
   validator call.

## Spec file format

`validate_biomarker_specs` checks `BIOMARKER_SPECS/round_<NNN>_candidates.json`.
Its shape is fixed; only the biology varies. This one-spec file passes the
validator as written. Its biology is illustrative, not a suggestion: take
operation, phenotype, group, marker, and region names from
`list_biomarker_primitives`, and statistics from the aggregation policy.

```json
{
  "name": "round_000_candidates",
  "version": 1,
  "provenance": {"author": "biomarker-round-propose", "outcome_isolated": true, "round_index": 0},
  "specs": [
    {
      "name": "patch_r000_example",
      "version": 1,
      "target": {
        "expr": {"op": "density", "args": [{"op": "select", "phenotype": "Fibroblast"}]}
      },
      "readout": {"regions": ["tumor_stroma_interface"], "stats": ["mean", "q90"]},
      "provenance": {"author": "biomarker-round-propose", "outcome_isolated": true},
      "definition": {
        "hypothesis": "...",
        "primitive_family": "density",
        "axis_tags": ["..."],
        "region_rationale": "..."
      }
    }
  ]
}
```

The validator stops at the first error it meets, so check every spec against
these rules before the first call:

- `version` is the integer `1` in the set and in every spec, never a string
  such as `"1.0.0"`.
- `definition` is a JSON object, never a prose string. Carry the candidate's
  ledger fields in it as key/value pairs. No key may name an outcome or
  clinical data: `outcome`, `event`, `label`, `response`, `prediction` (and
  their plurals), `survival_time`, and `clinical` are rejected.
- `select` takes no `args`. Its selector keys are `phenotype` (one name or a
  list of names), `group` and `marker_pos` (`{"<marker>": "positive"}`);
  `phenotypes` and `groups` are rejected. At least one is required, and they
  combine: a `select` carrying both `phenotype` and `marker_pos` is the
  marker-positive subset of that phenotype, not the whole phenotype and not
  every marker-positive cell.
- `readout.regions` equals the ledger row's `biologically_valid_regions`, and
  `readout.stats` lists that spec's declared statistics.

This section and the shared references are the complete spec schema. Read
only files inside this proposal workspace (`skills/` and `round/`). Do not
open, list, or search anything outside it, including the XMARK repository's
`src/`, `tests/`, or git history; the two commands above are
the only way to reach XMARK code.

## What the primitives compute

`list_biomarker_primitives` gives the vocabulary and each operation's argument and return
types, but not its meaning or its optional parameters. Both are below, exactly as the
interpreter evaluates them on one patch. Distances are micrometres on the patch's own
coordinates. "selection" is a `select` (or any expression returning a selection);
"labels" is `phenotype_label`.

Optional parameters sit beside `op`, never inside `args`:
`{"op": "<operation>", "args": [...], "radius_um": 30}`. Every `radius_um` must be positive.

Counting

- `count(selection)` — selected cells in the patch.
- `density(selection)` — selected cells divided by patch area, cells per um2.
- `fraction(selection)` — selected cells divided by `denom` (a selection) when given,
  otherwise by every cell in the patch.

Pairwise architecture. Each takes `radius_um`, default 50.

- `proximity(a, b)` — the share of a-cells with at least one b-cell within `radius_um`.
  Directed, so `(a, b)` and `(b, a)` differ. `contact_ratio(a, b)` is an alias of `proximity(a, b)`.
- `mixing(a, b)` — mean of the two directions.
- `co_neighborhood(a, b)` — geometric mean of the two directions.
- `barrier_score(source, target, blocker)` — co-proximity of source and blocker relative
  to target, computed as proximity(source to target) multiplied by proximity(blocker to target).
- `motif_enrich(a, b, c)` — proximity(a to b) multiplied by proximity(b to c).

Clustering and spatial pattern

- `component_count(selection)` and `component_size(selection)` — single-linkage clusters
  at `radius_um` (default 50), keeping clusters of at least `min_size` cells (default 1);
  the number of clusters, or the size of the largest.
- `ripley_k(selection)` — area-normalised count of ordered pairs closer than each radius in
  `radii` (default `[50.0]`), averaged over them.
- `dispersion(labels)` — mean nearest-neighbour distance among cells carrying label `label`
  (default 0), divided by the distance expected at the same density under a random
  arrangement: below 1 is clustered, above 1 is regular. Returns 0 below `min_count`
  (default 3) cells.

Composition, on the labels substrate

- `entropy(labels)` — compositional diversity over cell labels; `index` chooses
  `shannon` (default), `simpson` or `richness`. `entropy` called with no argument uses
  the patch's phenotypes. `diversity(labels)` is an alias of `entropy(labels)` and requires
  the `labels` argument.
- `transition(labels)` — entropy over the (own label, nearest-neighbour label) pairs.
- `interaction(labels)` — proximity from label `a` (default 0) to label `b` (default 1) at
  `radius_um`.
- `label_distance(labels)` — median, or mean with `summary: "mean"`, of the nearest-neighbour
  distance in um from label-`a` cells to label-`b` cells.
- `phenotype_label()` — the labels substrate. `phenotype_order`, a list of phenotype names,
  fixes which integer each phenotype gets, which is what `label`, `a` and `b` refer to
  (required for `dispersion`, `interaction`, and `label_distance`);
  without it the order is the patch's phenotypes sorted alphabetically.

Arithmetic and shaping

- `add`, `sub`, `mul`, `div` — folded left to right over scalar arguments; division by
  approximately zero yields 0.
- `neg`, `log1p` — negation and log(1 + x).
- `clip(scalar)` — bounded by `min` and `max`.
- `scalar` — the literal in `value`.
- `zscore(scalar)` — root-level operator (top of `target.expr` only) that standardises
  patch values to zero mean and unit variance within each slide.
- `field(name)` — a precomputed patch field listed in the catalog's `fields`.

## Required outputs

Write only under the supplied artifact directory:

- `ROUND_CANDIDATES.json`
- `BIOMARKER_SPECS/round_<NNN>_candidates.json`
- `ROUND_REASONING.json`

`ROUND_CANDIDATES.json` records `round_index`, status, exact candidate count,
readout policy, the candidate ledger, and any rejected/replaced drafts. Every
candidate record contains `candidate_uid`, `spec_name`, `hypothesis`,
`expected_bank_increment`, `differentiation_from_bank`, `primitive_family`,
`axis_tags`, `fidelity_risk`, `frontier_rationale`,
`biologically_valid_regions`, `region_rationale`, the exact `readout_columns`,
and `validation_status`.

Use these ledger field names and passing values exactly:

```json
{
  "round_index": 0,
  "status": "pass",
  "n_candidates": 10,
  "readout_policy": "agent_declared",
  "candidates": [
    {
      "candidate_uid": "r000_c001",
      "spec_name": "patch_r000_example",
      "hypothesis": "...",
      "expected_bank_increment": "...",
      "differentiation_from_bank": "...",
      "primitive_family": "...",
      "axis_tags": ["..."],
      "fidelity_risk": "...",
      "frontier_rationale": "...",
      "biologically_valid_regions": ["tumor_stroma_interface"],
      "region_rationale": "The hypothesis is localized to the tumor boundary; a whole-slide anchor would dilute that mechanism.",
      "readout_columns": [
        "patch_r000_example__tumor_stroma_interface__mean",
        "patch_r000_example__tumor_stroma_interface__q90"
      ],
      "validation_status": "pass"
    }
  ],
  "rejected_or_replaced": []
}
```

The count key is `n_candidates`, not `candidate_count`. It must equal both the
requested count and the length of `candidates`. Each ledger row's
`biologically_valid_regions` must exactly match its
`BiomarkerSpec.readout.regions`, and `region_rationale` must be non-empty.

For `agent_declared`, deployed column names follow the ordered concatenation of each
spec's `<spec_name>__<region>__<statistic>` Cartesian product. Make no clinical
performance claims in these artifacts.


## Round reasoning record (required)

Write `ROUND_REASONING.json` in the artifact directory. It is the auditable record
of how this round's candidates follow from the task, the panel, and the feedback: a
concise decision record, not hidden chain-of-thought. Do not copy task or panel
metadata into it; the runtime attaches that binding itself from `DESIGN_INPUT.json`.

```json
{
  "schema_version": 1,
  "round_index": 0,
  "feedback_used": [
    "<exact prior candidate name>: <what its status, singleton or delta showed>"
  ],
  "strategy_update": "<what changed this round, and which feedback caused it>",
  "candidate_decisions": [
    {
      "spec_name": "<exact spec name>",
      "hypothesis": "<the spatial mechanism being measured>",
      "task_link": "<why it bears on task.endpoint in task.disease>",
      "panel_link": "<which phenotypes, groups or markers it uses, and why they can measure it>",
      "feedback_response": "<which prior result it builds on or avoids>",
      "nearest_bank_concept": "<nearest prior candidate name, or none>",
      "differentiation": "<how it differs from that concept>",
      "expected_bank_increment": "<what it should add to the bank>",
      "falsification": "<the observation that would count against it>",
      "region_rationale": "<why this readout region>"
    }
  ]
}
```

`round_index` is `round.round_index`. The runtime rejects the whole attempt unless:

- `candidate_decisions` has exactly one entry per spec, and every field is non-empty;
- from round 1 on, at least one `feedback_used` entry quotes a name from
  `feedback.candidate_results` verbatim, and `strategy_update` states a concrete
  change (not "same", "none" or "unchanged");
- in round 0, `feedback_used` states that no prior feedback exists.

Check the record before finishing: add
`"reasoning": "<artifact dir>/ROUND_REASONING.json"` to the params of your final
`validate_biomarker_specs` call. That call applies the runtime's check and must pass.
Do not include case IDs, outcomes, predictions, or outer-test values.
