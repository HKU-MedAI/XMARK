# Aggregation policy

Allowed regions are `whole_slide`, `tumor_core`,
`tumor_stroma_interface`, and `infiltrating_edge`. Allowed statistics are
`mean`, `top10_mean`, `q75`, `q90`, `high_fraction_q75`, `std`, `iqr`,
`entropy`, `q10`, and `bottom10_mean`.

`agent_declared` preregisters a compact biologically motivated column list
without consulting outcomes.

The candidate-panel column list must exactly equal the declared
`<spec>__<region>__<stat>` Cartesian products after distillability filtering.
