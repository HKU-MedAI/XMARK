"""The XMARK biomarker grammar: specifications, identities and the patch interpreter."""

from xmark.grammar.identity import semantic_identity, with_identities
from xmark.grammar.primitives import materialize_patches, primitive_catalog
from xmark.grammar.spec import (
    READOUT_REGIONS,
    READOUT_STATS,
    BiomarkerSpec,
    BiomarkerSpecSet,
    SpecValidationError,
    spec_set_from_dict,
    validate_expression_vocabulary,
)

__all__ = [
    "READOUT_REGIONS",
    "READOUT_STATS",
    "BiomarkerSpec",
    "BiomarkerSpecSet",
    "SpecValidationError",
    "materialize_patches",
    "primitive_catalog",
    "semantic_identity",
    "spec_set_from_dict",
    "validate_expression_vocabulary",
    "with_identities",
]
