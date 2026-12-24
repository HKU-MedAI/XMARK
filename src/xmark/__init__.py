"""XMARK: agent-designed spatial-proteomics biomarkers inferred directly from H&E.

Package layout

- ``grammar``      the biomarker specification language and its patch-level interpreter
- ``reference``    paired reference cohort: cell-to-patch contexts and H&E design
- ``distill``      grouped ridge readouts of each biomarker from H&E patch features
- ``regions``      tissue regions of target slides from a frozen patch classifier
- ``readouts``     declared regional statistics of the readouts on target slides
- ``survival``     Cox screening on development folds and the elastic-net Cox panel model
- ``workflows``    the agent interface, biomarker bank, per-fold discovery and panel stage
"""

__version__ = "1.0.0"
