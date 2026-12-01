"""Build every per-protein method bundle that is scored in the paper.

Method names (directory names under ``<results_root>/<slug>/``):

=========================  ===================================================
``esmc``                   ungated ESM-C Jacobian
``esmc_of3gated_a<α>``     contact-gated Jacobian, α in {0.5, 1, 2, 5, 10}; a5 is the method
``esmc_of3gated_hard``     hard mask J ⊙ C
``esmc_of3gated_shuf_a5``  gate with shuffled contacts (α = 5)
``esmc_of3gated_shuf_hard``  hard mask with shuffled contacts
``esmc_esmfold2gated_a<α>``  gate with ESMFold2 contacts
``oracle_of3pred_adj``     contacts-only sectors (adjacency eigenvectors of the OF3 contact map)
``oracle_of3pred_lap``     contacts-only sectors (normalized-Laplacian eigenvectors)
``cons`` / ``cons_of3gated_a5``  conservation outer product, ungated / gated
``mi`` / ``mi_of3gated_a5``      alignment mutual information
``dca`` / ``dca_of3gated_a5``    mean-field Potts
``mpnn`` / ``mpnn_of3gated_a5``  ProteinMPNN synthetic-alignment mutual information
``sca_selfread`` / ``sca_of3gated_a5``  SCA matrix under the common read-out
``esmc_attn`` / ``esmc_attn_of3gated_a5``  ESM-C attention
=========================  ===================================================

Three read-out storage conventions are used, each matching the bundles behind
the reported numbers (see :func:`readout_bundle`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, position_map, save_bundle
from ..core.gate import (ALPHA, MIN_COVERAGE, alpha_tag, contacts_in_coupling_space, hard_mask,
                         shuffled_contacts, soft_gate)
from ..core.readout import adjacency_modes, apc, eigenmodes, laplacian_modes
from ..core.structure import CONTACT_THRESHOLD, contact_map, find_openfold3_model, load_predicted_chain

ALPHAS = (0.5, 1.0, 2.0, 5.0, 10.0)
CONTACT_METHOD = "oracle_of3pred_adj"  # bundle that carries the OF3 contact map


def _load(path: Path) -> dict:
    return np.load(path, allow_pickle=True).item()


def readout_bundle(coupling: np.ndarray, template: dict, *, convention: str,
                   n_modes: int = 10) -> dict:
    """Common read-out of a coupling matrix, stored as a standard bundle.

    ``convention``:

    ``"jacobian"``  APC with the diagonal zeroed before the means, applied to the
                    coupling after float32 storage; all eigenvectors kept (ESM-C
                    Jacobian, ungated and gated).
    ``"single"``    APC with the diagonal zeroed, applied to the float64 coupling;
                    all eigenvectors kept (MI and ProteinMPNN comparators).
    ``"standard"``  APC applied to the float64 coupling; the first ``n_modes``
                    eigenvectors kept (conservation, Potts, SCA, attention).
    ``"retained_diagonal"``  APC with self-couplings included in the means, all
                    eigenvectors, stored as float64 (the ESM-C read-out of the
                    SKEMPI panel, which predates the matched convention).

    Eigenvectors and eigenvalues are stored as float32. The APC-corrected matrix
    is stored as float64 under ``"jacobian"`` (the Louvain comparator reads it)
    and as float32 otherwise.
    """
    coupling = np.asarray(coupling)
    corrected_dtype = np.float32
    if convention == "jacobian":
        stored = coupling.astype(np.float32)
        corrected = apc(stored.astype(np.float64), zero_input_diagonal=True)
        vectors, values = eigenmodes(corrected)
        corrected_dtype = np.float64
    elif convention == "single":
        stored = coupling.astype(np.float32)
        corrected = apc(np.asarray(coupling, dtype=np.float64), zero_input_diagonal=True)
        vectors, values = eigenmodes(corrected)
    elif convention == "standard":
        stored = coupling.astype(np.float32)
        corrected = apc(np.asarray(coupling, dtype=np.float64))
        vectors, values = eigenmodes(corrected)
        vectors, values = vectors[:, :n_modes], values[:n_modes]
    elif convention == "retained_diagonal":
        stored = coupling
        corrected = apc(np.asarray(coupling, dtype=np.float64))
        vectors, values = eigenmodes(corrected)
        corrected_dtype = np.float64
    else:
        raise ValueError(f"unknown read-out convention {convention!r}")
    if convention != "retained_diagonal":
        vectors, values = vectors.astype(np.float32), values.astype(np.float32)
    if not (np.isfinite(vectors).all() and np.isfinite(values).all()):
        raise ValueError("read-out produced non-finite eigenvectors or eigenvalues")
    bundle = {
        "coupling": stored, "coupling_apc": corrected.astype(corrected_dtype),
        "matrix": corrected.astype(corrected_dtype), "eigenvectors": vectors, "eigenvalues": values,
        "sequence": template.get("sequence"),
        "canonical_sequence": template.get("canonical_sequence", template.get("sequence")),
    }
    if template.get("position_map") is not None:
        bundle["position_map"] = position_map(template)
    return bundle


def _write(results_root: Path, slug: str, method: str, bundle: dict, **metadata) -> None:
    save_bundle(Path(results_root) / slug / method, method, bundle,
                {"method": method, "length": int(bundle["eigenvectors"].shape[0]), **metadata})


# --------------------------------------------------------------------------- contacts

def contact_graph_bundles(results_root: Path, slug: str, n_modes: int = 5,
                          threshold: float = CONTACT_THRESHOLD) -> str:
    """``oracle_of3pred_adj`` and ``oracle_of3pred_lap`` from the rank-1 OpenFold3 model.

    The adjacency bundle's ``matrix`` is the OF3 contact map used by the gate.
    """
    of3_path = Path(results_root) / slug / "of3" / "of3_data.npy"
    if not of3_path.exists():
        return "no_of3_bundle"
    of3 = _load(of3_path)
    length = int(np.asarray(of3["eigenvectors"]).shape[0])
    model = find_openfold3_model(results_root, slug)
    if model is None:
        return "no_predicted_cif"
    coords, _sequence = load_predicted_chain(model)
    contacts = contact_map(coords, threshold=threshold)
    if contacts.shape[0] != length:
        return f"len_mismatch_{contacts.shape[0]}_vs_{length}"
    for method, modes in (("oracle_of3pred_lap", laplacian_modes), ("oracle_of3pred_adj", adjacency_modes)):
        bundle = {
            "eigenvectors": np.asarray(modes(contacts, n_modes), dtype=np.float32),
            "eigenvalues": np.arange(n_modes, 0, -1, dtype=np.float32),
            "matrix": contacts.astype(np.float32),
            "sequence": of3.get("sequence"),
            "canonical_sequence": of3.get("canonical_sequence", of3.get("sequence")),
            "position_map": position_map(of3),
        }
        _write(results_root, slug, method, bundle, source="of3_predicted_ca8A_contacts",
               extraction="laplacian" if method.endswith("lap") else "adjacency",
               n_modes=n_modes, contact_threshold=threshold, predicted_cif=str(model))
    return "ok"


def _of3_contacts(results_root: Path, slug: str, template: dict) -> tuple[np.ndarray, float] | None:
    path = Path(results_root) / slug / CONTACT_METHOD / f"{CONTACT_METHOD}_data.npy"
    if not path.exists():
        return None
    oracle = _load(path)
    contacts, coverage = contacts_in_coupling_space(position_map(template), oracle["matrix"],
                                                    position_map(oracle))
    np.fill_diagonal(contacts, 0.0)
    return contacts, coverage


# --------------------------------------------------------------------------- ESM-C gates

def esmc_bundle_matched(results_root: Path, slug: str, convention: str = "jacobian") -> str:
    """Rewrite ``esmc`` with the reported read-out (APC with zeroed diagonal, float32 vectors)."""
    esmc = load_bundle(results_root, slug, "esmc")
    bundle = readout_bundle(np.asarray(esmc["coupling"]), esmc, convention=convention)
    bundle["coupling"] = esmc["coupling"]
    _write(results_root, slug, "esmc", bundle, source="esmc_categorical_jacobian", convention=convention)
    return "ok"


def of3_gated_bundles(results_root: Path, slug: str, *, alphas=ALPHAS, hard: bool = True,
                      shuffle_rng: np.random.RandomState | None = None, control_alpha: float = ALPHA,
                      base_method: str = "esmc", prefix: str = "esmc_of3gated",
                      convention: str = "jacobian", min_coverage: float = MIN_COVERAGE) -> str:
    """Gate ``base_method``'s raw coupling with the OF3 contacts.

    ``shuffle_rng`` adds the shuffled-contact controls; the reported control
    used a single ``RandomState(0)`` passed through the proteins in sorted order.
    """
    base_path = Path(results_root) / slug / base_method / f"{base_method}_data.npy"
    if not base_path.exists():
        return f"no_{base_method}"
    base = _load(base_path)
    if base.get("coupling") is None:
        return "no_coupling"
    coupling = np.asarray(base["coupling"], dtype=np.float64)
    np.fill_diagonal(coupling, 0.0)
    found = _of3_contacts(results_root, slug, base)
    if found is None:
        return "no_of3_contacts"
    contacts, coverage = found
    if contacts.shape[0] != coupling.shape[0]:
        return f"shape_mismatch_{contacts.shape[0]}_vs_{coupling.shape[0]}"
    if coverage < min_coverage:
        return f"low_coverage_{coverage:.2f}"
    variants = {}
    if hard:
        variants[f"{prefix}_hard"] = (hard_mask(coupling, contacts), "hard_mask")
    for alpha in alphas:
        variants.setdefault(f"{prefix}_a{alpha_tag(alpha)}",
                            (soft_gate(coupling, contacts, alpha), f"soft_upweight_alpha{alpha:g}"))
    if shuffle_rng is not None:
        shuffled = shuffled_contacts(contacts, shuffle_rng)
        variants[f"{prefix}_shuf_a{alpha_tag(control_alpha)}"] = (
            soft_gate(coupling, shuffled, control_alpha), f"shuffled_soft_alpha{control_alpha:g}")
        variants[f"{prefix}_shuf_hard"] = (hard_mask(coupling, shuffled), "shuffled_hard_mask")
    for method, (gated, gate) in variants.items():
        if not np.any(gated):
            continue
        _write(results_root, slug, method, readout_bundle(gated, base, convention=convention),
               source=f"{base_method}_gated_by_of3_contacts", gate=gate, coverage=round(coverage, 3),
               convention=convention)
    return "ok"


def esmfold2_gated_bundles(results_root: Path, slug: str, alphas=ALPHAS, contacts_method: str = "esmfold2",
                           prefix: str = "esmc_esmfold2gated") -> str:
    """Gate the ESM-C coupling with ESMFold2 contacts (same residues; no re-indexing needed).

    ``contacts_method="esmfold2_minsep1"`` with another ``prefix`` builds the gates
    of the original-map sensitivity analysis next to the reported ones.
    """
    esmc_path = Path(results_root) / slug / "esmc" / "esmc_data.npy"
    ef2_path = Path(results_root) / slug / contacts_method / f"{contacts_method}_data.npy"
    if not esmc_path.exists():
        return "no_esmc"
    if not ef2_path.exists():
        return "no_esmfold2_contacts"
    esmc, ef2 = _load(esmc_path), _load(ef2_path)
    if (not esmc.get("sequence") or esmc["sequence"] != ef2.get("sequence")
            or esmc.get("position_map") is None
            or not np.array_equal(esmc["position_map"], ef2.get("position_map"))):
        return "sequence_or_position_map_mismatch"
    coupling = np.asarray(esmc["coupling"], dtype=np.float64).copy()
    np.fill_diagonal(coupling, 0.0)
    contacts = np.asarray(ef2["matrix"], dtype=np.float64).copy()
    if contacts.shape != coupling.shape:
        return f"shape_mismatch_{contacts.shape}_vs_{coupling.shape}"
    np.fill_diagonal(contacts, 0.0)
    for alpha in alphas:
        method = f"{prefix}_a{alpha_tag(alpha)}"
        gated = soft_gate(coupling, contacts, alpha)
        if not np.any(gated):
            continue
        _write(results_root, slug, method, readout_bundle(gated, esmc, convention="jacobian"),
               source="esmc_jacobian_gated_by_esmfold2_contacts", gate=f"soft_upweight_alpha{alpha:g}",
               contact_rule=ef2.get("contact_rule"), plddt=ef2.get("plddt"))
    return "ok"


# --------------------------------------------------------------------------- comparators

def _alignment(sca: dict) -> tuple[np.ndarray, np.ndarray] | None:
    msa = sca.get("msa_matrix")
    if msa is None or np.asarray(msa).size == 0:
        return None
    msa = np.asarray(msa)
    w = sca.get("weights")
    weights = (np.asarray(w, dtype=np.float64) if w is not None and np.asarray(w).size == msa.shape[0]
               else np.ones(msa.shape[0], dtype=np.float64))
    return msa, weights


def alignment_comparator_bundles(results_root: Path, slug: str, *, alpha: float = ALPHA,
                                 min_coverage: float = MIN_COVERAGE, dca_max_length: int = 1100) -> str:
    """Conservation, MI, Potts and SCA-matrix couplings from the SCA bundle's alignment, ungated and gated."""
    from ..comparators.alignment_couplings import conservation_coupling, mean_field_dca, mutual_information
    from ..models.sca import sca_matrix

    sca_path = Path(results_root) / slug / "sca" / "sca_data.npy"
    if not sca_path.exists():
        return "no_sca"
    sca = _load(sca_path)
    found = _alignment(sca)
    if found is None:
        return "no_msa"
    msa, weights = found
    length = msa.shape[1]
    if len(position_map(sca)) != length:
        return "position_map_mismatch"
    contacts_found = _of3_contacts(results_root, slug, sca)
    if contacts_found is None:
        return "no_of3_contacts"
    contacts, coverage = contacts_found
    if coverage < min_coverage:
        return f"low_coverage_{coverage:.2f}"
    tag = alpha_tag(alpha)
    families: list[tuple[str, np.ndarray | None, str]] = []
    families.append(("cons", conservation_coupling(msa, weights), "standard"))
    families.append(("mi", mutual_information(msa, weights), "single"))
    if length <= dca_max_length:
        try:
            dca = mean_field_dca(msa, weights)
            np.fill_diagonal(dca, 0.0)
            if np.all(np.isfinite(dca)) and np.any(dca):
                families.append(("dca", dca, "standard"))
        except np.linalg.LinAlgError:
            pass
    sca_coupling = np.asarray(sca_matrix(msa, weights), dtype=np.float64)
    np.fill_diagonal(sca_coupling, 0.0)
    families.append(("sca", sca_coupling, "standard"))
    for family, coupling, convention in families:
        ungated_name = "sca_selfread" if family == "sca" else family
        for method, matrix in ((ungated_name, coupling),
                               (f"{family}_of3gated_a{tag}", soft_gate(coupling, contacts, alpha))):
            if not np.any(matrix):
                continue
            _write(results_root, slug, method, readout_bundle(matrix, sca, convention=convention),
                   signal=family, convention=convention, coverage=round(coverage, 3),
                   n_sequences=int(msa.shape[0]))
    return "ok"


def proteinmpnn_bundles(results_root: Path, slug: str, *, alpha: float = ALPHA, min_sequences: int = 20) -> str:
    """Mutual information over the ProteinMPNN synthetic alignment, ungated and OF3-gated.

    The synthetic alignment is designed on the OF3 backbone, so it is indexed like
    the OF3 contact map and uses the contact-graph bundle as its template.
    """
    from ..comparators.alignment_couplings import mutual_information

    mpnn_path = Path(results_root) / slug / "mpnn" / "mpnn_msa.npy"
    oracle_path = Path(results_root) / slug / CONTACT_METHOD / f"{CONTACT_METHOD}_data.npy"
    if not mpnn_path.exists():
        return "no_mpnn"
    if not oracle_path.exists():
        return "no_oracle"
    msa = np.asarray(_load(mpnn_path).get("msa_matrix"))
    oracle = _load(oracle_path)
    if msa.ndim != 2 or msa.shape[0] < min_sequences:
        return "msa_too_small"
    raw = mutual_information(msa, np.ones(msa.shape[0], dtype=np.float64))
    contacts = np.asarray(oracle["matrix"], dtype=np.float64)
    if contacts.shape[0] != msa.shape[1]:
        return "shape_mismatch"
    np.fill_diagonal(contacts, 0.0)
    for method, matrix in (("mpnn", raw), (f"mpnn_of3gated_a{alpha_tag(alpha)}", soft_gate(raw, contacts, alpha))):
        if np.any(matrix):
            _write(results_root, slug, method, readout_bundle(matrix, oracle, convention="single"),
                   signal="proteinmpnn_mutual_information", n_sequences=int(msa.shape[0]))
    return "ok"


def experimental_graph_bundle(results_root: Path, row: dict, threshold: float = CONTACT_THRESHOLD,
                              min_coverage: float = 0.0) -> tuple[str, float, int]:
    """``experimental_adj``: deposited-structure contacts over the ESM-C rows that map to the structure.

    ``row`` is a structure-quality manifest row (``slug``, ``structure_path``,
    ``sequence_path``, ``best_chain``). Unmapped rows are left out of the graph, so
    a scorer's coverage is the structural coverage. Returns (status, coverage, contacts).
    """
    from ..core.structure import global_alignment, load_chain, read_sequence_file

    slug = row["slug"]
    esmc_path = Path(results_root) / slug / "esmc" / "esmc_data.npy"
    if not esmc_path.exists():
        return "no_esmc", float("nan"), 0
    esmc = _load(esmc_path)
    pmap = position_map(esmc)
    coords, _ids, structure_sequence = load_chain(Path(row["structure_path"]), row.get("best_chain") or "A")
    contacts = contact_map(coords, threshold=threshold)
    sample_to_structure = global_alignment(read_sequence_file(Path(row["sequence_path"])), structure_sequence)
    mapping = {m: sample_to_structure[int(s)] for m, s in enumerate(pmap) if int(s) in sample_to_structure}
    if not mapping:
        sequence = esmc.get("sequence")
        if isinstance(sequence, str) and len(sequence) == len(pmap):
            mapping = global_alignment(sequence, structure_sequence)
    if not mapping:
        return "unmapped", 0.0, 0
    rows = np.array(sorted(mapping), dtype=np.int64)
    structure_rows = np.array([mapping[int(i)] for i in rows], dtype=np.int64)
    keep = structure_rows < contacts.shape[0]
    rows, structure_rows = rows[keep], structure_rows[keep]
    coverage = float(rows.size / max(len(pmap), 1))
    if rows.size < 4:
        return "too_few_mapped", coverage, 0
    if coverage < min_coverage:
        return f"low_coverage_{coverage:.2f}", coverage, 0
    graph = contacts[np.ix_(structure_rows, structure_rows)].astype(np.int8)
    np.fill_diagonal(graph, 0)
    n_contacts = int(graph.sum() // 2)
    if n_contacts == 0:
        return "empty_contacts", coverage, 0
    save_bundle(Path(results_root) / slug / "experimental_adj", "experimental_adj",
                {"matrix": graph, "position_map": pmap[rows].astype(np.int64)},
                {"method": "experimental_adj", "structure_id": row.get("structure_id", ""),
                 "best_chain": row.get("best_chain") or "A", "coverage": round(coverage, 4),
                 "n_contacts": n_contacts, "contact_threshold": threshold})
    return "ok", coverage, n_contacts


def slugs_with(results_root: Path, method: str) -> list[str]:
    root = Path(results_root)
    return sorted(d.name for d in root.iterdir() if d.is_dir() and (d / method / f"{method}_data.npy").exists())
