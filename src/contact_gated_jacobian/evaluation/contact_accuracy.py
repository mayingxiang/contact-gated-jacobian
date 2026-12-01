"""Accuracy of OF3 and ESMFold2 contacts against experimental structures.

Predicted contacts are mapped to the experimental chain (row -> assay position by
the bundle's position map, assay -> structure by global alignment); experimental
contacts (Cα <= 8 Å, |i - j| > 3) are restricted to structure residues covered by
the prediction. Precision, recall and F1 are computed at minimum structure-index
separations 4, 12 and 24 (rounded to 4 decimals per protein). OF3 and ESMFold2
are compared with a paired Wilcoxon test over assays with both F1 values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.bundle import read_csv, write_csv
from ..core.records import RunRecord
from ..core.structure import contact_map, global_alignment, load_chain, read_sequence_file

SEPARATIONS = (4, 12, 24)
SOURCES = {"pdb_from_dataset_id", "uniprot_pdb"}


def _graph(results_root: Path, slug: str, method: str) -> dict | None:
    path = Path(results_root) / slug / method / f"{method}_data.npy"
    if not path.exists():
        return None
    bundle = np.load(path, allow_pickle=True).item()
    return bundle if bundle.get("matrix") is not None and bundle.get("position_map") is not None else None


def _row_to_structure(bundle: dict, sample_to_structure: dict, structure_sequence: str) -> dict[int, int]:
    raw = bundle["position_map"]
    if isinstance(raw, dict):
        n = int(np.asarray(bundle["matrix"]).shape[0])
        pmap = np.array([raw.get(str(i), raw.get(i, -1)) for i in range(n)], dtype=np.int64)
    else:
        pmap = np.asarray(raw, dtype=np.int64)
    mapping = {m: sample_to_structure[int(s)] for m, s in enumerate(pmap) if int(s) in sample_to_structure}
    if not mapping:
        sequence = bundle.get("sequence")
        if isinstance(sequence, str) and len(sequence) == len(pmap):
            mapping = global_alignment(sequence, structure_sequence)
    return mapping


def predicted_pairs(bundle: dict, sample_to_structure: dict, structure_sequence: str, min_sep: int):
    mapping = _row_to_structure(bundle, sample_to_structure, structure_sequence)
    covered = {int(s) for s in mapping.values()}
    pairs = set()
    for i, j in np.argwhere(np.asarray(bundle["matrix"]) > 0.5):
        i, j = int(i), int(j)
        if i >= j or i not in mapping or j not in mapping:
            continue
        a, b = sorted((mapping[i], mapping[j]))
        if b - a >= min_sep:
            pairs.add((a, b))
    return pairs, covered


def experimental_pairs(contacts: np.ndarray, covered: set, min_sep: int) -> set:
    return {(int(i), int(j)) for i, j in np.argwhere(np.asarray(contacts) > 0.5)
            if i < j and j - i >= min_sep and int(i) in covered and int(j) in covered}


def precision_recall_f1(predicted: set, observed: set) -> tuple[float, float, float]:
    tp = len(predicted & observed)
    precision = tp / len(predicted) if predicted else float("nan")
    recall = tp / len(observed) if observed else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if predicted and observed and precision + recall > 0 else float("nan")
    return precision, recall, f1


def removed_contacts(results_root: Path, reported: str = "esmfold2", original: str = "esmfold2_minsep1") -> list[dict]:
    """Per protein, the fraction of original ESMFold2 contacts removed by the |i - j| > 3 rule."""
    rows = []
    for protein in sorted(d for d in Path(results_root).iterdir() if d.is_dir()):
        maps = {name: _graph(results_root, protein.name, name) for name in (reported, original)}
        if any(m is None for m in maps.values()):
            continue
        n_new, n_old = (int(np.triu(np.asarray(maps[k]["matrix"]) > 0, 1).sum()) for k in (reported, original))
        rows.append({"slug": protein.name, "contacts_original": n_old, "contacts_reported": n_new,
                     "fraction_removed": (n_old - n_new) / n_old if n_old else None})
    return rows


def _paired_f1(rows: list[dict], a_name: str, b_name: str, sep: int, subset: set | None = None) -> dict:
    from scipy.stats import wilcoxon

    keep = [r for r in rows if (subset is None or r["slug"] in subset)
            and r[f"{a_name}_f1_sep{sep}"] != "" and r[f"{b_name}_f1_sep{sep}"] != ""]
    a = np.array([r[f"{a_name}_f1_sep{sep}"] for r in keep], dtype=np.float64)
    b = np.array([r[f"{b_name}_f1_sep{sep}"] for r in keep], dtype=np.float64)
    p = float(wilcoxon(a, b).pvalue) if a.size and np.any(a != b) else None
    return {"separation": sep, "n": int(a.size), f"{a_name}_mean_f1": round(float(a.mean()), 4) if a.size else None,
            f"{b_name}_mean_f1": round(float(b.mean()), 4) if b.size else None, "wilcoxon_p": p}


def run(results_root: Path, quality_manifest: Path, output_root: Path, graphs=("oracle_of3pred_adj", "esmfold2"),
        subset_scores: Path | None = None, subset_method: str = "esmc_esmfold2gated_a5") -> int:
    """F1 per protein and paired summaries over all assays.

    ``subset_scores`` (a per-protein score table, e.g. the ``geometry`` comparison's
    ``functional_site_per_sample.csv``) adds summaries restricted to the assays
    scored for ``subset_method`` (the 35-assay gate-score subset of the paper).
    The fraction of ESMFold2 contacts removed by the |i - j| > 3 rule is written
    when both ``esmfold2`` and ``esmfold2_minsep1`` maps exist.
    """
    from scipy.stats import wilcoxon

    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate contact-accuracy", dict(results_root=results_root, graphs=list(graphs)))
    rows = [r for r in read_csv(quality_manifest) if r.get("structure_source") in SOURCES
            and (r.get("structure_path") or "").strip() and (r.get("quality_status") or "").lower() != "unusable"]
    out = []
    for row in rows:
        slug = row["slug"]
        try:
            coords, _ids, structure_sequence = load_chain(Path(row["structure_path"]), row.get("best_chain") or "A")
            contacts = contact_map(coords)
            sample_to_structure = global_alignment(read_sequence_file(Path(row["sequence_path"])), structure_sequence)
        except Exception:  # noqa: BLE001 - structure unreadable; skipped
            continue
        bundles = {g: _graph(results_root, slug, g) for g in graphs}
        if any(b is None for b in bundles.values()):
            continue
        result = {"slug": slug, "dataset_id": row.get("dataset_id", ""), "structure_id": row.get("structure_id", "")}
        for sep in SEPARATIONS:
            for name, bundle in bundles.items():
                predicted, covered = predicted_pairs(bundle, sample_to_structure, structure_sequence, sep)
                p, r, f = precision_recall_f1(predicted, experimental_pairs(contacts, covered, sep))
                for key, value in (("precision", p), ("recall", r), ("f1", f)):
                    result[f"{name}_{key}_sep{sep}"] = round(value, 4) if value == value else ""
        out.append(result)
    a_name, b_name = graphs
    summary = [{"cohort": "all", **_paired_f1(out, a_name, b_name, sep)} for sep in SEPARATIONS]
    if subset_scores:
        subset = {r["slug"] for r in read_csv(subset_scores) if r.get("method") == subset_method}
        summary += [{"cohort": f"scored_{subset_method}", **_paired_f1(out, a_name, b_name, sep, subset)}
                    for sep in SEPARATIONS]
    write_csv(output_root / "contact_accuracy_per_protein.csv", out)
    removed = removed_contacts(results_root)
    if removed:
        fractions = [r["fraction_removed"] for r in removed if r["fraction_removed"] is not None]
        write_csv(output_root / "esmfold2_removed_contacts.csv", removed)
        summary.append({"cohort": "esmfold2_rule_change", "n": len(fractions),
                        "mean_fraction_removed": float(np.mean(fractions)) if fractions else None})
    write_csv(output_root / "contact_accuracy_summary.csv", summary)
    record.finish("complete", n_proteins=len(out), summary=summary)
    return 0
