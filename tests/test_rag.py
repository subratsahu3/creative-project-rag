"""Unit and integration tests for Creative Project RAG."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creative_rag import HybridRAGIndex, generate_blueprint, load_and_chunk_sources


class TestCreativeRAG(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)

        (root / "chemistry").mkdir()
        (root / "chemistry" / "spectroscopy.md").write_text(
            "# Raman Spectroscopy Toolkit\n\n"
            "Automated baseline correction, peak fitting, and interactive IR/Raman spectrum visualization "
            "for chemistry lab analysis and functional group identification.\n",
            encoding="utf-8",
        )

        (root / "quantum").mkdir()
        (root / "quantum" / "mpemba.md").write_text(
            "# Quantum Mpemba Spin Chain\n\n"
            "Exact Davies Liouvillian superoperator simulation showing Schur-Horn unitary bounds "
            "and non-Markovian information backflow accelerating spin-chain thermalization.\n",
            encoding="utf-8",
        )

        (root / "agents").mkdir()
        (root / "agents" / "gibbsswarm.md").write_text(
            "# GibbsSwarm Multi-Agent Consensus\n\n"
            "Chemical reaction network scheduling for autonomous AI agent swarms using Boltzmann routing, "
            "Hill-type allosteric inhibition, and Lyapunov free-energy stability.\n",
            encoding="utf-8",
        )

        # Must be ignored by secret filter
        (root / ".env").write_text("SECRET_KEY=should_never_be_indexed_1234567890", encoding="utf-8")
        # Must be ignored by excluded dir filter
        (root / "node_modules").mkdir()
        (root / "node_modules" / "pkg.md").write_text(
            "# Node Junk\n\nThis chunk must never enter the retrieval index because it lives in node_modules.\n",
            encoding="utf-8",
        )

        self.root = root
        self.chunks = load_and_chunk_sources([root / "chemistry", root / "quantum", root / "agents"])
        self.index = HybridRAGIndex(self.chunks)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_excludes_secrets_and_node_modules(self) -> None:
        all_chunks = load_and_chunk_sources([self.root])
        joined = "\n".join(c.text for c in all_chunks)
        self.assertNotIn("should_never_be_indexed", joined)
        self.assertNotIn("must never enter", joined)
        self.assertEqual(self.index.stats()["total_domains"], 3)

    def test_hybrid_search_ranks_relevant_chunk_first(self) -> None:
        hits = self.index.search("Schur-Horn Liouvillian thermalization", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["domain"], "quantum")
        self.assertGreater(float(hits[0]["score"]), 0.0)

    def test_cross_domain_ideation_cites_multiple_domains(self) -> None:
        res = generate_blueprint(
            self.index,
            "interactive chemistry AI spectroscopy swarm",
            top_k=3,
            use_llm=False,
        )
        self.assertEqual(res["mode"], "local")
        self.assertGreaterEqual(len(res["domains_used"]), 2)
        self.assertIn("Creative Project Blueprint", str(res["blueprint_md"]))

    def test_save_and_load_roundtrip(self) -> None:
        idx_file = self.root / "out" / "rag_index.json"
        self.index.save(idx_file)
        reloaded = HybridRAGIndex.load(idx_file)
        self.assertEqual(reloaded.stats()["total_chunks"], self.index.stats()["total_chunks"])
        hits = reloaded.search("Boltzmann allosteric swarm", top_k=1)
        self.assertEqual(hits[0]["domain"], "agents")


if __name__ == "__main__":
    unittest.main()
