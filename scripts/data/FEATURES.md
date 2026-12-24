# Patch features (TRIDENT)

Patch-feature extraction settings used for the ORION-CRC → TCGA-CRC DSS example configuration:

| set | cohort | lattice | encoder | dim | used for |
|---|---|---|---|---|---|
| A | ORION-CRC (41 registered H&E sections) | 788 px, 0 overlap, native 0.325 um/px (256.1 um field) | CONCH v1.5 (`conch_v15`) | 768 | source distiller (H&E -> cell-table targets) |
| B | TCGA-CRC (599 of 624 DX slides) | 512 px at 20x, 0 overlap (1024 level-0 px at 0.25 um/px = 256.0 um) | CONCH v1.5 (`conch_v15`) | 768 | target deployment of the distiller |
| C | TCGA-CRC (same 599 slides) | centred 224 px crop of every set-B patch (448 level-0 px, 112 um) | H-optimus-1 (`hoptimus1`) | 1536 | input to the frozen 4-class region classifier |

All three were made with TRIDENT (https://github.com/mahmoodlab/TRIDENT, `run_batch_of_slides.py`).
Both encoders are gated on Hugging Face (CONCH v1.5 is
`MahmoodLab/conchv1_5`, or `MahmoodLab/TITAN` in older TRIDENT versions; H-optimus-1 is
`bioptimus/H-optimus-1`): accept their licences and log in first.

CLI note: older TRIDENT versions use `--batch_size` as the feature batch size. The newer one has
`--feat_batch_size` for features, and `--batch_size` / `--seg_batch_size` for segmentation. In both,
`--remove_holes` produces `holes_are_tissue: false`.

## Tissue segmentation (A and B)

Both cohorts: HEST segmenter (the TRIDENT default), confidence threshold 0.5 (default), segmentation at
10x (`seg_mag: 10`, HEST's native magnification), and **holes excluded** (`holes_are_tissue: false`).

```bash
python run_batch_of_slides.py --task seg --wsi_dir $WSI --job_dir $JOB \
    --segmenter hest --seg_conf_thresh 0.5 --remove_holes --gpu 0 --skip_errors
```

TCGA segmentation config (`$JOB/_config_segmentation.json`):
`{"seg_mag": 10, "holes_are_tissue": false, "batch_size": 64, "max_workers": 8, "skip_errors": true}`.
ORION uses the same settings: `seg_mag 10`, `holes_are_tissue false`, `batch_size 64`, `max_workers 8`.

## A. ORION-CRC, 788 px, CONCH v1.5

Input: the 41 registered H&E images (`*-registered.ome.tif`) from the public ORION-CRC release.
`scripts/data/reference/orion_crc_expected_slides.csv` lists their names. Put them (or links to them) in one folder.

ORION is scanned at 0.325 um/px. TRIDENT buckets 0.3 <= mpp < 0.6 as "20x" and so does no resampling
at `--mag 20`. A 788 px patch therefore covers 788 x 0.325 = 256.1 um, matching the TCGA field
(0.04 % mismatch). The CONCH v1.5 transform resizes every patch to 448 px.

```bash
WSI=/data/orion/registered_he          # 41 x *-registered.ome.tif
JOB=/data/orion/trident                # segmentation output also lives here
python run_batch_of_slides.py --task seg    --wsi_dir $WSI --job_dir $JOB --wsi_ext .tif --segmenter hest --remove_holes --skip_errors --gpu 0
python run_batch_of_slides.py --task coords --wsi_dir $WSI --job_dir $JOB --wsi_ext .tif --mag 20 --patch_size 788 --overlap 0 --min_tissue_proportion 0.0 --skip_errors
python run_batch_of_slides.py --task feat   --wsi_dir $WSI --job_dir $JOB --wsi_ext .tif --mag 20 --patch_size 788 --overlap 0 \
       --patch_encoder conch_v15 --batch_size 32 --skip_errors --gpu 0      # newer TRIDENT: --feat_batch_size 32
```

Extraction parameters (`$JOB/20x_788px_0px_overlap/_config_coords.json`, `_config_feats_conch_v15.json`):
`target_magnification 20, patch_size 788, overlap 0, min_tissue_proportion 0.0, wsi_ext [".tif"]`, and
`coords_dir 20x_788px_0px_overlap, saveas h5, batch_limit 32`.

Output: `$JOB/20x_788px_0px_overlap/features_conch_v15/<scan>-registered.ome.h5`, with `features (N,768)`,
`coords (N,2)` and `coords.attrs patch_size = patch_size_level0 = 788`. The reference has 41 files and
183,591 patches. Per-slide counts are in the `n_patches_788px_conch_v15` column of
`scripts/data/reference/orion_crc_expected_slides.csv`.

The processed ORION-CRC intermediates XMARK reads (cell tables, alignment, these features,
`FEATURE_MANIFEST.json`, `case_slide_mapping.csv`) are not distributed with this repository;
this section documents how their features were made.

## B. TCGA-CRC, 512 px at 20x, CONCH v1.5

Input: all diagnostic (DX, FFPE) slides of TCGA-COAD and TCGA-READ from the GDC portal. The paper
used 624 `.svs` (623 primary `-01Z-`, 1 metastatic `-06Z-`), all with a 40x (about 0.25 um/px) level 0.

```bash
WSI=/data/tcga_crc/wsi                 # 624 x *.svs
JOB=/data/tcga_crc/trident
python run_batch_of_slides.py --task seg    --wsi_dir $WSI --job_dir $JOB --segmenter hest --remove_holes --skip_errors --gpu 0
python run_batch_of_slides.py --task coords --wsi_dir $WSI --job_dir $JOB --mag 20 --patch_size 512 --overlap 0 --min_tissue_proportion 0.0 --skip_errors
python run_batch_of_slides.py --task feat   --wsi_dir $WSI --job_dir $JOB --mag 20 --patch_size 512 --overlap 0 \
       --patch_encoder conch_v15 --batch_size 512 --skip_errors --gpu 0     # newer TRIDENT: --feat_batch_size 512
```

Extraction parameters: coords `target_magnification 20, patch_size 512, overlap 0, min_tissue_proportion 0.0,
max_workers 8`; feats `coords_dir 20x_512px_0px_overlap, saveas h5, batch_limit 512`.
The coords H5 attributes read `patch_size 512, patch_size_level0 1024, level0_magnification 40`.

Expected coverage: **599 feature files**. The remaining 25 slides
(`scripts/data/reference/tcga_crc_unfeaturised_slides.txt`) lack embedded microns-per-pixel (MPP)
metadata and are excluded during cohort construction (each is the sole slide of its case).
`build_tcga_inputs.py` constructs the analysis spine from the featurised slides; pass
`--exclude-slides scripts/data/reference/tcga_crc_unfeaturised_slides.txt` if custom MPP metadata is supplied and
exact alignment to the 515 / 523 / 66 cohort is desired.

## C. TCGA-CRC centred 224 px crop, H-optimus-1

The region classifier was trained on 224 x 224 px Kather patches at 0.5 um/px (112 um). Set C feeds it
the same field: the centred 224 px (20x) crop of every set-B 512 px patch. That crop is 448 level-0 px,
offset by (1024 - 448) / 2 = **288 level-0 px** on both axes. It keeps exactly one row per set-B
patch, in the same order.

`extract_center_crop_features.py` extracts set C:

```bash
python scripts/data/extract_center_crop_features.py --wsi_dir $WSI --job_dir $JOB \
    --source_coords_dir 20x_512px_0px_overlap --output_dir 20x_224px_center_from_512px_0px_overlap \
    --source_patch_size 512 --crop_patch_size 224 --patch_encoder hoptimus1 --batch_size 512 --gpu 0 --skip_errors
```

Reference configuration (`_config_center_crop_224_from_512.json`):

```json
{"batch_size": 512, "cache_batch_size": 8, "crop_anchor": "center", "crop_patch_size": 224,
 "custom_list_of_wsis": null, "custom_mpp_keys": null, "max_workers": 1,
 "out_of_bounds_policy": "black_padding_preserve_center_order_and_count",
 "output_dir": "20x_224px_center_from_512px_0px_overlap", "patch_encoder": "hoptimus1",
 "patch_encoder_ckpt_path": null, "preserve_source_row_count": true, "reader_type": null,
 "search_nested": false, "skip_errors": true, "source_coords_dir": "20x_512px_0px_overlap",
 "source_patch_size": 512, "wsi_ext": null}
```

Each output H5 holds `coords` (crop top-left, level 0), `source_coords` (parent 512 px top-left),
`source_indices`, `features (N,1536)`, `crop_padding_fraction` and `crop_fully_outside`. The `coords`
attributes are `crop_offset_level0 288`, `patch_size 224`, `patch_size_level0 448`,
`level0_magnification 40`, `target_magnification 20`,
`out_of_bounds_policy black_padding_preserve_center_order_and_count`, plus counts. Crops extending past
the slide boundary are black-padded to preserve a one-to-one row mapping with set B.

Output files are written to `$JOB/20x_224px_center_from_512px_0px_overlap/features_hoptimus1/`;
to match `experiments/tcga_crc_dss/config.json`, place or symlink that directory at
`data/tcga_crc/features_hoptimus1_224/` (and set B's `features_conch_v15/` at
`data/tcga_crc/features_conch_v15/`).

XMARK verifies row by row that `source_coords` equals the set-B `coords` of the same slide.

The script reads each crop at level 0 and resizes 448 -> 224 with PIL's default (bicubic) filter;
minor floating-point differences may occur across image-reader or library versions.
