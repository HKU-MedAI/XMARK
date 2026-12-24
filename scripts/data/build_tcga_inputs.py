#!/usr/bin/env python3
"""Build the TCGA-CRC DSS target inputs XMARK reads: outcome table + analysis slide mapping.

Public sources
  * Clinical: cBioPortal study ``coadread_tcga_pan_can_atlas_2018`` (TCGA PanCanAtlas
    Colorectal Adenocarcinoma). Either the datahub file ``data_clinical_patient.txt``
    (columns PATIENT_ID, DSS_STATUS, DSS_MONTHS) or the website export
    ``coadread_tcga_pan_can_atlas_2018_clinical_data.tsv`` (columns "Patient ID",
    "Disease-specific Survival status", "Months of disease-specific survival") is
    accepted; the format is detected from the header.
  * Slides: the TCGA-COAD + TCGA-READ diagnostic (DX) FFPE whole-slide images from the
    GDC (624 .svs), featurised with TRIDENT as described in FEATURES.md.

Rule (identical to the paper's)
  1. Usable slide = has BOTH the CONCH v1.5 512 px distiller features and the
     H-optimus-1 224 px centre-crop region-classifier features. In the paper cohort 599 of
     624 slides meet this criterion (590 cases); the remaining 25 lack embedded
     microns-per-pixel metadata and are listed in
     scripts/data/reference/tcga_crc_unfeaturised_slides.txt (pass --exclude-slides if
     supplying custom MPP metadata to match the 515 / 523 / 66 cohort).
  2. Case = TCGA barcode prefix TCGA-XX-XXXX of the slide name.
  3. Keep cases with a PanCanAtlas clinical row (558 in the paper), a parseable DSS
     status (0/1) and DSS months > 0 (515 cases, 66 DSS events).
  4. Analysis slides = every usable slide of a kept case (523 slides).

Outputs (under --output-dir, e.g. data/tcga_crc)
  clinical_dss.csv                 case_id, DSS_months, DSS_event   (515 rows)
  case_slide_mapping.csv           case_id, slide_id                (523 rows)
  INPUT_SUMMARY.json               counts at every step + md5s

Both CSVs are written with the csv module defaults (CRLF line ends), as the paper
files were; with the datahub clinical file they are byte-identical to the paper's
(md5s below). The outer/inner TSS-grouped folds are then built by make_splits.py
from these two files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

TCGA_CASE_RE = re.compile(r"^(TCGA-[A-Za-z0-9]+-[A-Za-z0-9]+)")
_MISSING = frozenset({"", "NA", "N/A", "NAN", "NOT REPORTED", "[NOT AVAILABLE]", "[UNKNOWN]", "[NOT APPLICABLE]", "[DISCREPANCY]"})

PAPER_COUNTS = {"cases": 515, "slides": 523, "events": 66}
PAPER_MD5 = {
    "clinical_dss.csv": "44759ba6ba6d00b9a52dd6d16d4d63b5",
    "case_slide_mapping.csv": "17862491f09a616b222da32afda98ea8",
}

FORMATS = {
    "datahub": {"patient": "PATIENT_ID", "status": "DSS_STATUS", "months": "DSS_MONTHS"},
    "export": {
        "patient": "Patient ID",
        "status": "Disease-specific Survival status",
        "months": "Months of disease-specific survival",
    },
}


def _clean(value) -> str:
    text = str(value or "").strip()
    return "" if text.upper() in _MISSING else text


def _months(value) -> float | None:
    text = _clean(value)
    if not text:
        return None
    parsed = float(text)
    return parsed if parsed == parsed and abs(parsed) != float("inf") else None


def _event(value) -> int | None:
    text = _clean(value)
    if not text:
        return None
    prefix = text.split(":", 1)[0].strip()
    if prefix not in {"0", "1"}:
        raise ValueError(f"Unexpected TCGA DSS status: {value!r}")
    return int(prefix)


def case_from_slide(name: str) -> str:
    match = TCGA_CASE_RE.match(name)
    if match is None:
        raise ValueError(f"Cannot derive a TCGA case id from {name!r}")
    return match.group(1).upper()


def read_clinical(path: Path) -> tuple[str, str, dict[str, dict[str, str]]]:
    """Return (format, md5, {case_id: {"months_raw", "status_raw"}}) for every patient row."""
    data = path.read_bytes()
    lines = data.decode("utf-8-sig").splitlines()
    body = [line for line in lines if not line.startswith("#")]
    reader = csv.DictReader(body, delimiter="\t")
    fields = set(reader.fieldnames or [])
    fmt = next((name for name, cols in FORMATS.items() if set(cols.values()) <= fields), None)
    if fmt is None:
        raise ValueError(f"{path}: neither cBioPortal datahub nor export DSS columns found")
    cols = FORMATS[fmt]
    rows: dict[str, dict[str, str]] = {}
    for raw in reader:
        case_id = _clean(raw[cols["patient"]]).upper()
        if not case_id:
            continue
        row = {"months_raw": (raw[cols["months"]] or "").strip(), "status_raw": (raw[cols["status"]] or "").strip()}
        previous = rows.get(case_id)
        if previous is not None and previous != row:
            raise ValueError(f"Conflicting clinical rows for {case_id}")
        rows[case_id] = row
    return fmt, hashlib.md5(data).hexdigest(), rows


def stems_in(directory: Path) -> set[str]:
    stems = {path.stem for path in directory.glob("*.h5")}
    if not stems:
        raise ValueError(f"No .h5 files in {directory}")
    return stems


def stems_from_list(path: Path) -> set[str]:
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(re.sub(r"\.(h5|svs)$", "", Path(line).name))
    return out


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def build(args: argparse.Namespace) -> dict:
    # 1. usable slides
    sources: list[tuple[str, set[str]]] = []
    if args.distiller_feature_dir:
        sources.append((f"distiller:{args.distiller_feature_dir.name}", stems_in(args.distiller_feature_dir)))
    if args.classifier_feature_dir:
        sources.append((f"classifier:{args.classifier_feature_dir.name}", stems_in(args.classifier_feature_dir)))
    for path in args.slide_list or []:
        sources.append((f"list:{path.name}", stems_from_list(path)))
    if not sources:
        raise SystemExit("Give --distiller-feature-dir and --classifier-feature-dir (or --slide-list).")
    usable = set.intersection(*(stems for _, stems in sources))
    excluded = set()
    for path in args.exclude_slides or []:
        excluded |= stems_from_list(path)
    n_excluded_present = len(usable & excluded)
    usable -= excluded

    by_case: dict[str, list[str]] = {}
    for slide_id in sorted(usable):
        by_case.setdefault(case_from_slide(slide_id), []).append(slide_id)

    # 2-3. clinical spine
    fmt, clinical_md5, clinical = read_clinical(args.clinical)
    with_row = sorted(case for case in by_case if case in clinical)
    drop_reasons: Counter[str] = Counter()
    spine: list[tuple[str, str, int]] = []
    for case_id in with_row:
        row = clinical[case_id]
        months = _months(row["months_raw"])
        event = _event(row["status_raw"])
        if months is None or event is None:
            drop_reasons["missing_dss_time_or_status"] += 1
            continue
        if months <= 0:
            drop_reasons["dss_months_le_0"] += 1
            continue
        spine.append((case_id, row["months_raw"], event))

    # 4. analysis slides
    mapping = [(case_id, slide_id) for case_id, _, _ in spine for slide_id in by_case[case_id]]

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    clinical_path = out / "clinical_dss.csv"
    mapping_path = out / "case_slide_mapping.csv"
    with clinical_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "DSS_months", "DSS_event"])
        writer.writerows(spine)
    with mapping_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "slide_id"])
        writer.writerows(mapping)

    n_events = sum(event for _, _, event in spine)
    sites = Counter(case.split("-")[1] for case, _, _ in spine)
    summary = {
        "schema_version": 1,
        "cohort_id": "tcga_crc",
        "endpoint": "DSS",
        "clinical_source": {"path_name": args.clinical.name, "format": fmt, "md5": clinical_md5},
        "slide_sources": [{"source": name, "n_slides": len(stems)} for name, stems in sources],
        "n_usable_slides_before_exclusion": len(usable) + n_excluded_present,
        "n_excluded_slides_present": n_excluded_present,
        "n_usable_slides": len(usable),
        "n_usable_cases": len(by_case),
        "n_cases_with_clinical_row": len(with_row),
        "n_cases_dropped": dict(drop_reasons),
        "n_cases": len(spine),
        "n_events": n_events,
        "n_slides": len(mapping),
        "n_cases_with_2plus_slides": sum(len(by_case[c]) > 1 for c, _, _ in spine),
        "n_tissue_source_sites": len(sites),
        "largest_sites": dict(sites.most_common(3)),
        "md5": {"clinical_dss.csv": md5(clinical_path), "case_slide_mapping.csv": md5(mapping_path)},
        "paper_md5": PAPER_MD5,
    }
    if args.wsi_list:
        wsis = stems_from_list(args.wsi_list)
        summary["n_wsis_listed"] = len(wsis)
        summary["n_wsis_without_features"] = len(wsis - usable - excluded)
    (out / "INPUT_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clinical", type=Path, required=True, help="cBioPortal data_clinical_patient.txt or *_clinical_data.tsv export.")
    parser.add_argument("--distiller-feature-dir", type=Path, help="TRIDENT .../20x_512px_0px_overlap/features_conch_v15")
    parser.add_argument("--classifier-feature-dir", type=Path, help=".../20x_224px_center_from_512px_0px_overlap/features_hoptimus1")
    parser.add_argument("--slide-list", type=Path, nargs="*", help="Alternative to the feature dirs: text file(s) of slide names; their intersection is used (e.g. scripts/data/reference/tcga_crc_featurised_slides.txt).")
    parser.add_argument("--exclude-slides", type=Path, nargs="*", help="Text file(s) of slide names to drop (e.g. scripts/data/reference/tcga_crc_unfeaturised_slides.txt).")
    parser.add_argument("--wsi-list", type=Path, help="Optional list of all downloaded WSIs, only for the coverage report.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-checks", action="store_true", help="Do not fail when counts differ from the paper (515 / 523 / 66).")
    args = parser.parse_args()
    summary = build(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    got = {"cases": summary["n_cases"], "slides": summary["n_slides"], "events": summary["n_events"]}
    for name, want in PAPER_MD5.items():
        status = "identical to paper" if summary["md5"][name] == want else "DIFFERS from paper"
        print(f"{name}: md5 {summary['md5'][name]} ({status})")
    if got != PAPER_COUNTS:
        message = f"counts {got} differ from the paper spine {PAPER_COUNTS}"
        if args.no_checks:
            print("WARNING:", message)
        else:
            raise SystemExit(message)
    print(f"OK: {got['cases']} cases / {got['slides']} slides / {got['events']} DSS events")


if __name__ == "__main__":
    main()
