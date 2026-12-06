from types import SimpleNamespace

import pytest
import torch

from data.custom_datasets import PointerChasingDataset
from tasks.pointer_chasing.utils import prepare_model, solve, parse_notes, follow, baseline_accuracy
from utils.losses import image_classification_loss

HOPS = [1, 2, 3, 4, 5, 6]


@pytest.fixture(scope='module', params=['nomem', 'mem'])
def dataset(request):
    return PointerChasingDataset(request.param, hops=HOPS, n_per_hop=500, seed=123)


def test_targets_match_reference_solver(dataset):
    assert all(solve(t, dataset.variant) == y for t, y in zip(dataset.texts, dataset.targets.tolist()))


def test_puzzle_format(dataset):
    for t, h in zip(dataset.texts, dataset.hops_per_item.tolist()):
        assert len(t) == dataset.seq_len
        links, start = parse_notes(t)
        assert len(links) == dataset.n_notes                     # every note starts at a different letter
        ends = [e for e in links.values() if e in PointerChasingDataset.DIGITS]
        assert len(ends) == len(set(ends))                       # every chain ends in its own digit
        path, end = follow(links, start)
        assert len(path) == h and end in PointerChasingDataset.DIGITS


def test_targets_are_balanced(dataset):
    counts = torch.bincount(dataset.targets, minlength=dataset.n_classes).float() / len(dataset)
    assert (counts - 1 / dataset.n_classes).abs().max() < 0.05


def test_longest_chain_shortcut_is_limited(dataset):
    """Where the twin fits, answering for a longest chain without reading the question is at most a coin flip.
    Longer asked chains (5-6 links with 8 notes) have no twin, so that shortcut solves them; no claim is made there."""
    shortcut = baseline_accuracy(dataset)
    with_twin = [h for h in HOPS if 2 * h <= dataset.n_notes]
    assert all(shortcut[h] < 0.57 for h in with_twin)
    if dataset.variant == 'mem':     # the twin always has the opposite answer, so the shortcut is a coin flip
        assert all(abs(shortcut[h] - 0.5) < 0.07 for h in with_twin)
    assert all(shortcut[h] == 1.0 for h in HOPS if 2 * h > dataset.n_notes)


def test_mem_twin_has_opposite_answer():
    d = PointerChasingDataset('mem', hops=HOPS, n_per_hop=200, seed=7)
    n_checked = 0
    for t, roles, y, h in zip(d.texts, d.roles, d.targets.tolist(), d.hops_per_item.tolist()):
        notes = [t[4 * j:4 * j + 3] for j in range(d.n_notes)]
        twin_roots = [n[0] for n, (kind, pos) in zip(notes, roles) if kind == 'twin' and pos == 0]
        assert len(twin_roots) == (1 if 2 * h <= d.n_notes else 0)     # a twin exactly where it fits
        if twin_roots:
            assert solve(t[:-2] + twin_roots[0] + '=', 'mem') == 1 - y
            n_checked += 1
    assert n_checked > 0


def test_generation_is_reproducible_and_exclude_works():
    a = PointerChasingDataset('nomem', hops=[1, 2], n_per_hop=50, seed=5)
    b = PointerChasingDataset('nomem', hops=[1, 2], n_per_hop=50, seed=5)
    assert a.texts == b.texts and torch.equal(a.targets, b.targets)
    c = PointerChasingDataset('nomem', hops=[1, 2], n_per_hop=50, seed=5, exclude=a.texts[:10])
    assert len(c) == len(a) - len(set(a.texts[:10])) and not set(c.texts) & set(a.texts[:10])


@pytest.mark.parametrize('variant', ['nomem', 'mem'])
def test_ctm_trains_one_step(variant):
    data = PointerChasingDataset(variant, hops=[1, 2, 3], n_per_hop=16, seed=0)
    args = SimpleNamespace(model_type='ctm', iterations=4, d_model=32, d_input=16, heads=2, n_synch_out=16,
                           n_synch_action=16, synapse_depth=1, memory_length=4, deep_memory=True,
                           memory_hidden_dims=4, do_normalisation=False, out_dims=data.n_classes, dropout=0.0,
                           neuron_select_type='random-pairing', n_random_pairing_self=0, n_notes=data.n_notes)
    model = prepare_model(args, 'cpu')
    x, y = data.inputs[:8], data.targets[:8]
    predictions, certainties, _ = model(x)
    assert predictions.shape == (8, data.n_classes, 4) and certainties.shape == (8, 2, 4)
    loss, _ = image_classification_loss(predictions, certainties, y, use_most_certain=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.backbone.parameters())
