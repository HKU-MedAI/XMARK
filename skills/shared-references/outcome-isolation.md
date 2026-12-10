# Outcome isolation

Proposal, grammar validation, source-target construction, distillation,
deployment, and readout materialization must not read outcomes, clinical rows,
labels, predictions, outer-test evidence, or final-validation evidence.

The agent receives static task metadata and aggregate bank evidence only.
Distillability measures H&E recovery of a source-derived target rather than
endpoint validation. Payload and schema guards reject outcome-bearing keys, and
every agent session is logged in full for audit.
