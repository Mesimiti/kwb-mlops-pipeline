import numpy as np
from kwb_pipeline import (
    load_or_seed_dataset,
    check_prereq_dag,
    layer_shapes_and_macs,
    softmax_entropy_guard,
)


def test_dataset_and_dag():
    df = load_or_seed_dataset()
    assert len(df) >= 100
    assert check_prereq_dag() == 4


def test_layer_math_and_entropy_guard():
    stats = layer_shapes_and_macs()
    assert stats["bwd_macs_est"] == 2 * stats["fwd_macs"]

    confident = softmax_entropy_guard(np.array([0.85, 0.25, 0.10]))
    assert confident["abstain"] is False

    uncertain = softmax_entropy_guard(np.array([0.31, 0.30, 0.29]))
    assert uncertain["abstain"] is True