from __future__ import annotations

import importlib
import unittest

# Explicit architectural contract: every spatial_imc submodule must import cleanly
# in a core-only environment (heavy deps like torch/timm/pycolmap/redis/boto3 stay lazy).
CORE_IMPORTABLE_MODULES = [
    "spatial_imc",
    "spatial_imc.cli",
    "spatial_imc.config",
    "spatial_imc.diagnostics.fold",
    "spatial_imc.governance.spec_gate",
    "spatial_imc.graph_ml.edge_pruner",
    "spatial_imc.retrieval.dinov2_retriever",
    "spatial_imc.foundation.cgrsb",
    "spatial_imc.foundation.da3_reconstructor",
    "spatial_imc.foundation.partition",
    "spatial_imc.foundation.route",
    "spatial_imc.foundation.fuse",
    "spatial_imc.foundation.hybrid_pipeline",
    "spatial_imc.foundation.orchestrator",
    "spatial_imc.reconstruction.ply_exporter",
    "spatial_imc.web.job_manager",
    "spatial_imc.web.distributed",
]


class TestImportContract(unittest.TestCase):
    def test_all_core_modules_import_without_heavy_top_level_side_effects(self) -> None:
        for name in CORE_IMPORTABLE_MODULES:
            with self.subTest(module=name):
                mod = importlib.import_module(name)
                self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
