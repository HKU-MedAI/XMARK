#!/usr/bin/env python3
"""H-optimus-1 features of the centred 224 px crop of every TRIDENT 512 px patch (TCGA-CRC).

For each slide with a TRIDENT coords file ``<job_dir>/<source_coords_dir>/patches/<slide>_patches.h5``
(512 px at 20x; on a 40x level-0 slide that is 1024 level-0 px):

  * crop_level0 = crop_patch_size * patch_size_level0 / patch_size   (224 -> 448 level-0 px)
  * offset      = (patch_size_level0 - crop_level0) // 2              (288 level-0 px)
  * the crop starting at source_coord + offset is read at level 0 with zero-padding
    outside the slide boundary ("black_padding_preserve_center_order_and_count",
    preserving one-to-one row alignment with the parent grid), resized to 224 x 224 and
    encoded with TRIDENT's ``hoptimus1`` encoder
    (bioptimus/H-optimus-1, 1536-d).

Output ``<job_dir>/<output_dir>/features_hoptimus1/<slide>.h5`` with datasets
  coords (N,2) int64            top-left of the 224 crop, level-0 px
  source_coords (N,2) int64     top-left of the parent 512 patch, level-0 px
  source_indices (N,) int64     row index in the parent coords file
  features (N,1536) float32
  crop_padding_fraction (N,) float32, crop_fully_outside (N,) uint8
and the attributes listed in FEATURES.md. XMARK checks that source_coords equals the
CONCH v1.5 512 px feature coords row by row.

Requires: trident (https://github.com/mahmoodlab/TRIDENT), openslide-python, h5py,
torch, Pillow, and access to the gated Hugging Face model bioptimus/H-optimus-1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

WSI_EXTS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn")


def load_encoder(name: str, ckpt: str | None):
    try:
        from trident.patch_encoder_models import encoder_factory
    except ImportError:  # older TRIDENT layout
        from trident.patch_encoder_models.load import encoder_factory
    kwargs = {"weights_path": ckpt} if ckpt else {}
    return encoder_factory(name, **kwargs)


def find_wsi(wsi_dir: Path, slide: str) -> Path:
    for ext in WSI_EXTS:
        path = wsi_dir / f"{slide}{ext}"
        if path.is_file():
            return path
    exts = {ext.lower() for ext in WSI_EXTS}
    for path in sorted(wsi_dir.iterdir()):
        if path.is_file() and path.stem == slide and path.suffix.lower() in exts:
            return path
    raise FileNotFoundError(f"No WSI for {slide} in {wsi_dir}")


def read_crop(osr, x: int, y: int, size_l0: int, out_size: int) -> tuple[Image.Image, float, bool]:
    """Level-0 crop with explicit black padding outside the slide, resized to out_size."""
    width, height = osr.dimensions
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + size_l0, width), min(y + size_l0, height)
    canvas = Image.new("RGB", (size_l0, size_l0), (0, 0, 0))
    inside = max(0, x1 - x0) * max(0, y1 - y0)
    if inside > 0:
        region = osr.read_region((x0, y0), 0, (x1 - x0, y1 - y0))
        rgba = Image.new("RGBA", region.size, (0, 0, 0, 255))
        rgba.alpha_composite(region.convert("RGBA"))
        canvas.paste(rgba.convert("RGB"), (x0 - x, y0 - y))
    if size_l0 != out_size:
        canvas = canvas.resize((out_size, out_size))  # PIL default (bicubic), as TRIDENT's patcher
    padding = 1.0 - inside / float(size_l0 * size_l0)
    return canvas, float(padding), inside == 0


def process_slide(args, encoder, device, coords_path: Path, out_dir: Path) -> str:
    slide = coords_path.name[: -len("_patches.h5")]
    out_path = out_dir / f"{slide}.h5"
    if out_path.exists() and not args.overwrite:
        return f"{slide}: exists, skipped"
    import openslide

    with h5py.File(coords_path, "r") as handle:
        src = np.asarray(handle["coords"][:, :2], dtype=np.int64)
        attrs = dict(handle["coords"].attrs)
    patch_size = int(attrs["patch_size"])
    patch_size_level0 = int(attrs["patch_size_level0"])
    if patch_size != args.source_patch_size:
        raise ValueError(f"{slide}: source patch_size {patch_size} != {args.source_patch_size}")
    crop_l0 = int(round(args.crop_patch_size * patch_size_level0 / patch_size))
    offset = (patch_size_level0 - crop_l0) // 2
    crops = src + offset

    osr = openslide.OpenSlide(str(find_wsi(args.wsi_dir, slide)))
    transform = encoder.eval_transforms
    precision = getattr(encoder, "precision", torch.float32)
    feats, pads, outside = [], [], []
    batch: list[torch.Tensor] = []

    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=precision, enabled=precision != torch.float32):
            y = encoder(x)
        feats.append(y.float().cpu().numpy())
        batch.clear()

    for cx, cy in crops.tolist():
        img, pad, fully = read_crop(osr, int(cx), int(cy), crop_l0, args.crop_patch_size)
        pads.append(pad)
        outside.append(fully)
        batch.append(transform(img))
        if len(batch) == args.batch_size:
            flush()
    flush()
    osr.close()
    features = np.concatenate(feats, axis=0).astype(np.float32) if feats else np.zeros((0, 1536), np.float32)
    pads_arr = np.asarray(pads, dtype=np.float32)
    outside_arr = np.asarray(outside, dtype=np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        d = f.create_dataset("coords", data=crops)
        d.attrs.update(
            {
                "coordinate_semantics": "actual_224_crop_top_left_level0",
                "crop_anchor": "center",
                "crop_offset_level0": np.int64(offset),
                "fully_outside_crop_count": np.int64(outside_arr.sum()),
                "level0_magnification": np.int64(attrs.get("level0_magnification", 0)),
                "name": slide,
                "out_of_bounds_policy": "black_padding_preserve_center_order_and_count",
                "output_feature_count": np.int64(len(crops)),
                "overlap": np.int64(0),
                "padded_crop_count": np.int64((pads_arr > 0).sum()),
                "patch_size": np.int64(args.crop_patch_size),
                "patch_size_level0": np.int64(crop_l0),
                "source_coordinate_count": np.int64(len(src)),
                "source_coords_path": str(coords_path),
                "source_overlap": np.int64(attrs.get("overlap", 0)),
                "source_patch_size": np.int64(patch_size),
                "source_patch_size_level0": np.int64(patch_size_level0),
                "target_magnification": np.int64(attrs.get("target_magnification", 20)),
            }
        )
        f.create_dataset("crop_fully_outside", data=outside_arr).attrs["semantics"] = "1_when_centered_224_crop_contains_no_source_wsi_pixels"
        f.create_dataset("crop_padding_fraction", data=pads_arr).attrs["semantics"] = "fraction_of_requested_224_crop_outside_level0_wsi_bounds"
        fd = f.create_dataset("features", data=features)
        fd.attrs.update({"crop_anchor": "center", "crop_patch_size": np.int64(args.crop_patch_size), "encoder": args.patch_encoder, "name": slide, "source_patch_size": np.int64(patch_size)})
        sd = f.create_dataset("source_coords", data=src)
        sd.attrs.update({"coordinate_semantics": "source_512_patch_top_left_level0", "name": slide, "overlap": np.int64(attrs.get("overlap", 0)), "patch_size": np.int64(patch_size), "patch_size_level0": np.int64(patch_size_level0)})
        f.create_dataset("source_indices", data=np.arange(len(src), dtype=np.int64)).attrs["semantics"] = "zero_based_row_index_in_source_512_coordinate_file"
    tmp.replace(out_path)
    return f"{slide}: Features extracted. padded_crops={int((pads_arr > 0).sum())}; fully_outside_crops={int(outside_arr.sum())}."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wsi_dir", type=Path, required=True)
    p.add_argument("--job_dir", type=Path, required=True, help="TRIDENT job dir holding <source_coords_dir>/patches/.")
    p.add_argument("--source_coords_dir", default="20x_512px_0px_overlap")
    p.add_argument("--output_dir", default="20x_224px_center_from_512px_0px_overlap")
    p.add_argument("--source_patch_size", type=int, default=512)
    p.add_argument("--crop_patch_size", type=int, default=224)
    p.add_argument("--patch_encoder", default="hoptimus1")
    p.add_argument("--patch_encoder_ckpt_path", default=None)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--custom_list_of_wsis", type=Path, default=None, help="Optional text file of slide names to process.")
    p.add_argument("--skip_errors", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(args.patch_encoder, args.patch_encoder_ckpt_path).to(device).eval()
    coords_dir = args.job_dir / args.source_coords_dir / "patches"
    out_dir = args.job_dir / args.output_dir / f"features_{args.patch_encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = None
    if args.custom_list_of_wsis:
        selected = {Path(line.strip()).stem for line in args.custom_list_of_wsis.read_text().splitlines() if line.strip()}
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({"crop_anchor": "center", "out_of_bounds_policy": "black_padding_preserve_center_order_and_count", "preserve_source_row_count": True})
    (args.job_dir / args.output_dir / "_config_center_crop_224_from_512.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    log = (args.job_dir / args.output_dir / f"_logs_features_{args.patch_encoder}.txt").open("a")
    for coords_path in sorted(coords_dir.glob("*_patches.h5")):
        slide = coords_path.name[: -len("_patches.h5")]
        if selected is not None and slide not in selected:
            continue
        t0 = time.time()
        try:
            msg = process_slide(args, encoder, device, coords_path, out_dir)
        except Exception as exc:  # noqa: BLE001
            if not args.skip_errors:
                raise
            msg = f"{slide}: ERROR: {exc}"
        print(f"{msg} ({time.time() - t0:.1f}s)", flush=True)
        log.write(msg + "\n")
        log.flush()
    log.close()


if __name__ == "__main__":
    main()
