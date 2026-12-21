# Copyright 2026 Luis Mantilla
# Licensed under the Apache License, Version 2.0.
"""Check PyGridSynth imports against the target unitary."""

import numpy as np
import pytest

import mentpy as mp


def unitary(gates):
    wire = mp.from_gridsynth(gates)
    assert not wire.trainable_nodes
    assert len(wire.input_nodes) == len(wire.quantum_output_nodes) == 1
    return np.column_stack(
        [
            mp.PatternSimulator(wire, state).run([], output_form="sv")
            for state in np.eye(2)
        ]
    )


@pytest.mark.parametrize("theta", ["0.45", "-1.13", "0.001"])
def test_synthesized_rotation(theta):
    from mpmath import mpf
    from pygridsynth import gridsynth_gates

    gates = gridsynth_gates(mpf(theta), mpf("1e-4"))
    actual = unitary(gates)
    target = np.diag(np.exp(0.5j * float(theta) * np.array([-1, 1])))
    phase = np.vdot(actual, target)
    assert np.linalg.norm(actual * phase / abs(phase) - target, ord=2) < 1e-4


def test_gate_order_and_global_phase():
    for gates, expected in [
        ("", np.eye(2)),
        ("W", np.eye(2)),
        ("HXW", np.array([[1, 1], [-1, 1]]) / np.sqrt(2)),
    ]:
        actual = unitary(gates)
        np.testing.assert_allclose(
            actual * np.vdot(actual, expected) / 2, expected, atol=1e-12
        )


def test_invalid_gate():
    with pytest.raises(ValueError, match="Unsupported PyGridSynth gate"):
        mp.from_gridsynth("Q")
    with pytest.raises(TypeError, match="string"):
        mp.from_gridsynth(None)
