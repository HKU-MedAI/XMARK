# Region classifier (`data/region_classifier/model.pt`)

## What it is

A frozen **linear 4-class patch classifier** on H-optimus-1 features. It labels each target patch
`tumor`, `stroma`, `immune` or `other`. It is trained solely on public NCT-CRC-HE-100K colorectal
tissue patches without exposure to TCGA, ORION, or clinical outcomes.

| | |
|---|---|
| file | `model.pt`, 43,785 bytes, sha256 `4e85e2239975e7cc2694ccdc07f5326511edc4fee9b04fb60186cee2f6a91127` |
| format | `torch.save` of a plain dict (load with `torch.load(path, map_location="cpu", weights_only=True)`) |
| `state_dict` | `mean (1,1536)`, `std (1,1536)` (train-set feature z-scoring), `classifier.weight (4,1536)`, `classifier.bias (4,)` |
| other keys | `input_dim 1536`, `num_classes 4`, `hidden_dim 0`, `dropout 0.0`, `raw_labels = region_labels = ["tumor","stroma","immune","other"]`, `raw_to_region` (identity), `encoder "hoptimus1"`, `encoder_model "hf-hub:bioptimus/H-optimus-1"`, `metrics`, `config`, `outcome_isolated True` |
| forward | `logits = ((x - mean) / std) @ W.T + b`, then softmax and argmax |

Validation (CRC-VAL-HE-7K, 7,180 patches): accuracy 0.969, macro-F1 0.942, one-vs-rest AUROC 0.995.

## How it was trained

The checkpoint is not part of the source tree; its weights are included in the Colab model bundle
(`colab/XMARK_colab.ipynb`, CC BY-NC-ND 4.0). The recipe below specifies how to train it.

Data (public, Kather et al., Zenodo record 1214456):
- train: `NCT-CRC-HE-100K-NONORM`, 100,000 patches. This is the non-Macenko-normalised version,
  chosen to match raw-stain deployment tiles.
- validation: `CRC-VAL-HE-7K`, 7,180 patches.

All patches are 224 x 224 px at 0.5 um/px. Their 9 classes map to the four targets as follows:

| Kather class | target |
|---|---|
| TUM | tumor |
| STR | stroma |
| LYM | immune |
| ADI, BACK, DEB, MUC, MUS, NORM | other |

Labels come from the class folder names.

Procedure:

1. Feature extraction.
   - Model: `timm.create_model("hf-hub:bioptimus/H-optimus-1", pretrained=True, num_classes=0, init_values=1e-5, dynamic_img_size=False)`.
   - Preprocessing: timm's eval transform from `resolve_model_data_config`.
   - Output: the 1536-d class-token output, batch 128.
2. Head training.
   - Model: `nn.Linear(1536, 4)` on features z-scored with the train mean and std (std < 1e-6 set to 1).
   - Loss: cross-entropy with class weights = inverse train frequency, rescaled to mean 1.
   - Optimiser: AdamW, lr 1e-3, weight decay 1e-4, batch 4096, 50 epochs, seed 13.
   - Model selection: the epoch with the best macro-F1 on CRC-VAL-HE-7K is kept.

The paper used the checkpoint with the sha256 above. H-optimus-1 and anything derived from it are for non-commercial research
use only (CC-BY-NC-ND 4.0).

## How XMARK uses it

The classifier is applied only to the target cohort. The source distiller is trained on
all reference patches without region filtering. The code is `src/xmark/regions.py`.

1. Input: for each target slide, the H-optimus-1 features of the centred 224 px crop of each
   512 px patch (see FEATURES.md). XMARK checks that the crop file's `source_coords` equal the
   CONCH v1.5 512 px feature `coords`, so every distiller patch has exactly one region label.
2. `LinearRegionClassifier` loads the checkpoint only if it is linear (`hidden_dim 0`) with `mean`,
   `std`, `classifier.weight` and `classifier.bias`, applies the stored z-scoring and the linear
   layer, and takes the argmax.
3. `region_masks` turns the hard labels into geometric regions on the 512 px patch grid. Distances
   are between patch top-left coordinates in level-0 px; the example config sets
   `band_distance_px 1536` (1.5 patches) and `core_margin_distance_px 2048` (2 patches):
   - `whole_slide`: every patch, including `other`;
   - `tumor_core`: tumor patches more than 2048 px from any stroma patch;
   - `tumor_stroma_interface`: tumor patches within 1536 px of stroma, plus stroma patches within
     1536 px of tumor;
   - `infiltrating_edge`: immune patches within 1536 px of the interface.

   When a region would otherwise be empty: no core becomes tumor minus interface, then all tumor;
   no edge becomes immune within 1536 px of tumor, then the interface.
4. Each proposed biomarker declares the region(s) its readout is pooled over (one or two); the
   deployed linear readout is computed per patch and aggregated over those regions.
