import pytest
import torch

from models.utils import add_coord_dim, compute_decay, compute_normalized_entropy


def test_compute_decay_validates_clamp_lims_length():
    params = torch.tensor([1.0, 2.0])
    with pytest.raises(AssertionError):
        compute_decay(3, params, clamp_lims=(0,))
    out = compute_decay(3, params, clamp_lims=(0, 15))
    assert out.shape == (3, 2)


def test_add_coord_dim_handles_unit_spatial_dims():
    x = torch.zeros(2, 1, 1)
    coords = add_coord_dim(x, scaled=True)
    assert coords.shape == (2, 1, 1, 2)
    assert torch.isfinite(coords).all()


def test_compute_normalized_entropy_handles_single_class_and_dtype():
    logits_single = torch.zeros(2, 1)
    ent_single = compute_normalized_entropy(logits_single)
    assert torch.equal(ent_single, torch.zeros(2))

    logits_multi = torch.zeros(2, 4, dtype=torch.float64)
    ent_multi = compute_normalized_entropy(logits_multi)
    assert ent_multi.dtype == torch.float64
    assert torch.allclose(ent_multi, torch.ones(2, dtype=torch.float64))
