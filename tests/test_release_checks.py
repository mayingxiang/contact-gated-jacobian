"""Input checks that stop a run instead of producing silently wrong results."""

import csv
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from contact_gated_jacobian import cli
from contact_gated_jacobian.core import structure
from contact_gated_jacobian.data import structures


def write_cif(path: Path, chains: list[tuple[str, int]], residue: dict[str, str] | None = None) -> Path:
    lines = ["data_test", "loop_", "_atom_site.group_PDB", "_atom_site.label_atom_id", "_atom_site.label_comp_id",
             "_atom_site.auth_asym_id", "_atom_site.auth_seq_id", "_atom_site.Cartn_x", "_atom_site.Cartn_y",
             "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num"]
    for chain, n in chains:
        for i in range(n):
            name = (residue or {}).get(chain, "ALA")
            lines.append(f"ATOM CA {name} {chain} {i + 1} {3.8 * i:.3f} 0.000 0.000 1")
            lines.append(f"ATOM CB {name} {chain} {i + 1} {3.8 * i:.3f} 1.000 0.000 1")
    lines.append("#")
    path.write_text("\n".join(lines) + "\n")
    return path


def parse(argv):
    with redirect_stderr(io.StringIO()):
        return cli.build_parser().parse_args(argv)


class ParserTests(unittest.TestCase):
    def test_protein_needs_exactly_one_sequence_input(self):
        with self.assertRaises(SystemExit):
            parse(["protein", "--structure", "s.cif", "--output", "o"])
        with self.assertRaises(SystemExit):
            parse(["protein", "--sequence", "ACD", "--sequence-file", "a.fasta", "--structure", "s.cif", "--output", "o"])
        self.assertEqual(parse(["protein", "--sequence", "ACD", "--structure", "s.cif", "--output", "o"]).sequence, "ACD")

    def test_sae_needs_output(self):
        with self.assertRaises(SystemExit):
            parse(["model", "sae", "--results-root", "r"])

    def test_burial_takes_no_method_or_readout_options(self):
        base = ["evaluate", "burial", "--results-root", "r", "--output", "o", "--annotations", "a", "--metadata", "m",
                "--graph", "of3"]
        parse(base)
        with self.assertRaises(SystemExit):
            parse(base + ["--methods", "esmc"])

    def test_unknown_benchmark_label_is_an_error(self):
        with self.assertRaises(SystemExit):
            cli.main(["benchmark", "run", "--proteingym-root", "r", "--output", "o", "--labels", "curated_parent"])
        with self.assertRaises(SystemExit):
            cli.main(["benchmark", "summarize", "--output", "o", "--labels", "alpha_controls__esmc_of3gated_a5_vs_esmc"])


class InputTests(unittest.TestCase):
    def test_empty_slugs_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            listed = Path(tmp) / "slugs.txt"
            listed.write_text("\n  \n")
            with self.assertRaises(ValueError):
                cli._slugs(Path(tmp), "esmc", None, listed)

    def test_multi_record_fasta_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "two.fasta"
            fasta.write_text(">a\nACDE\n>b\nFGHI\n")
            with self.assertRaises(ValueError):
                structure.read_sequence_file(fasta)
            fasta.write_text(">a\nACDE\nFG\n")
            self.assertEqual(structure.read_sequence_file(fasta), "ACDEFG")

    def test_mmcif_chain_choice_counts_ca_and_breaks_ties_by_file_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = {"A": "GLY", "B": "ALA"}
            _coords, sequence = structure.load_predicted_chain(write_cif(Path(tmp) / "a.cif", [("B", 5), ("A", 5)], names))
            self.assertEqual(sequence, "AAAAA")
            _coords, sequence = structure.load_predicted_chain(write_cif(Path(tmp) / "b.cif", [("B", 4), ("A", 6)], names))
            self.assertEqual(sequence, "GGGGGG")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_unverifiable_jacobian_cache_is_refused(self):
        from contact_gated_jacobian.models import esmc

        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "jacobian.npy", np.zeros((4, 4), dtype=np.float32))
            with self.assertRaises(ValueError):
                esmc.run("ACDE", Path(tmp), device="cpu")
            (Path(tmp) / "jacobian.json").write_text('{"model": "esmc_600m", "length": 4, "sequence_sha256": "x"}')
            with self.assertRaises(ValueError):
                esmc.run("ACDE", Path(tmp), device="cpu")

    def test_summarize_requires_metadata(self):
        from contact_gated_jacobian.pipeline import benchmark

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                benchmark.summarize(Path(tmp), Path(tmp) / "missing.csv")


class FetchListedTests(unittest.TestCase):
    def test_listed_structures_keep_chain_and_flag_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slug, pdb in (("p1", "1ABC"), ("p2", "2DEF")):
                (root / "structures" / slug).mkdir(parents=True)
                write_cif(root / "structures" / slug / f"{pdb}.cif", [("A", 40), ("B", 10)])
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["slug", "structure_source", "structure_id", "best_chain",
                                                            "best_chain_residues", "quality_status", "structure_path"])
                writer.writeheader()
                writer.writerow({"slug": "p1", "structure_source": "uniprot_pdb", "structure_id": "1abc",
                                 "best_chain": "A", "best_chain_residues": 40, "quality_status": "usable",
                                 "structure_path": "structures/p1/1ABC.cif"})
                writer.writerow({"slug": "p2", "structure_source": "pdb_from_dataset_id", "structure_id": "2DEF",
                                 "best_chain": "B", "best_chain_residues": 12, "quality_status": "usable",
                                 "structure_path": "structures/p2/2DEF.cif"})
            out, problems = structures.fetch_listed(manifest, root / "structures", root / "inputs", root / "local.csv")
            with out.open() as handle:
                rows = {r["slug"]: r for r in csv.DictReader(handle)}
            self.assertEqual(problems, 1)
            self.assertEqual(rows["p1"]["chain_residues_match"], "True")
            self.assertEqual(rows["p2"]["chain_residues_match"], "False")
            self.assertEqual(rows["p1"]["download_status"], "existing")
            self.assertTrue(rows["p1"]["structure_path"].endswith("structures/p1/1ABC.cif"))
            self.assertTrue(rows["p1"]["sequence_path"].endswith("inputs/p1/p1_sequence.txt"))


if __name__ == "__main__":
    unittest.main()
