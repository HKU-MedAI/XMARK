# Biomarker grammar

Biomarkers are declarative JSON specifications, never executable Python.
`list_biomarker_primitives` is authoritative for operations, phenotypes,
groups, markers, regions, statistics, and each operation's typed signature.
`select` returns a `selection`; `phenotype_label` returns a whole-cell
`labels` substrate. Operations such as `dispersion`, `diversity`,
`interaction`, `label_distance`, and `transition` require that labels
substrate and must not receive a selection. Pass it through the ordinary
positional `args` list, for example
`{"op":"diversity","args":[{"op":"phenotype_label"}]}`. Never use
`label` or `labels` as a named child-expression field; the substrate always
travels through `args`, while `label`, `a` and `b` are integer indices into it.

A set contains `name`, `version`, `provenance`, and `specs`. Each spec contains
`name`, `version`, `target.expr`, `readout.regions`, `readout.stats`,
`provenance`, and `definition`. Names match `^patch_[a-zA-Z0-9_]+$`.

The interpreter covers selection/fields/scalars; count, density, fraction, entropy,
diversity, transition, dispersion, component count/size, and Ripley-K;
proximity, mixing, co-neighborhood, contact, barrier, motif, interaction, and
label distance; and the admitted arithmetic transforms.

Only `validate_biomarker_specs` determines whether a proposed spec is valid.
