"""Regression coverage for errors during single-structure inference."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from prosst.structure import quantizer


def test_subgraph_failure_preserves_original_exception():
    graph = SimpleNamespace(aa_seq="AG", node_s=[0, 1])
    error = RuntimeError("CUDA error: no kernel image is available")
    with patch.object(quantizer, "generate_graph", return_value=graph), patch.object(
        quantizer, "generate_pos_subgraph", side_effect=error
    ):
        with pytest.raises(RuntimeError) as caught:
            quantizer.pdb_converter(["sample.pdb"], None, 1, 10)
    assert caught.value is error
