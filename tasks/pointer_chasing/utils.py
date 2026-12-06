import random

import torch
import torch.nn as nn

from data.custom_datasets import PointerChasingDataset
from models.ctm import ContinuousThoughtMachine


class NoteBackbone(nn.Module):
    """
    Turns a puzzle (character ids, shape (B, n_notes*4 + 3)) into one token per note plus one for
    the question, so that attention picks whole notes.

    A note "x>y;" becomes E_src[x] + E_tgt[y]; the question "?s=" becomes E_qry[s]. A learned
    position embedding over the n_notes + 1 tokens is added. Output: (B, d, n_notes + 1), the
    (B, C, L) layout the CTM's backbones produce, with the question token last.
    """
    def __init__(self, d, n_notes):
        super().__init__()
        V = len(PointerChasingDataset.VOCAB)
        self.n_notes = n_notes
        self.src, self.tgt, self.qry = nn.Embedding(V, d), nn.Embedding(V, d), nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.randn(n_notes + 1, d) * 0.02)

    def forward(self, x):
        notes = x[:, :self.n_notes * 4].view(x.size(0), self.n_notes, 4)
        note_tokens = self.src(notes[..., 0]) + self.tgt(notes[..., 2])
        question_token = self.qry(x[:, self.n_notes * 4 + 1]).unsqueeze(1)
        tokens = torch.cat((note_tokens, question_token), 1) + self.pos
        return tokens.transpose(1, 2)


def prepare_model(args, device):
    """Builds the CTM with the note-level input stage swapped in."""
    if args.model_type == 'ctm':
        model = ContinuousThoughtMachine(
            iterations=args.iterations,
            d_model=args.d_model,
            d_input=args.d_input,
            heads=args.heads,
            n_synch_out=args.n_synch_out,
            n_synch_action=args.n_synch_action,
            synapse_depth=args.synapse_depth,
            memory_length=args.memory_length,
            deep_nlms=args.deep_memory,
            memory_hidden_dims=args.memory_hidden_dims,
            do_layernorm_nlm=args.do_normalisation,
            backbone_type='parity_backbone',      # gives d_backbone = d_input; replaced below
            positional_embedding_type='none',     # positions are added by NoteBackbone
            out_dims=args.out_dims,
            prediction_reshaper=[-1],
            dropout=args.dropout,
            neuron_select_type=args.neuron_select_type,
            n_random_pairing_self=args.n_random_pairing_self,
        )
    else:
        raise ValueError(args.model_type)
    model.backbone = NoteBackbone(args.d_input, args.n_notes)
    return model.to(device)


# --- Reference solver and baselines (no learning) ---

def parse_notes(text):
    """Returns {source: target} for the notes, and the start letter."""
    body, start = text[:-3], text[-2]
    notes = [body[i:i + 4] for i in range(0, len(body), 4)]
    return {n[0]: n[2] for n in notes}, start


def follow(links, start):
    """The letters visited from `start` (the start included), and the digit reached."""
    path, x = [], start
    while x in links:
        path.append(x)
        x = links[x]
    return path, x


def solve(text, variant):
    links, start = parse_notes(text)
    path, end = follow(links, start)
    if variant == 'nomem':
        return int(end)
    n_not = sum(c in PointerChasingDataset.NEGATION_LETTERS for c in path)
    return int(n_not % 2 == 0)


def longest_chain_baseline(text, variant, rng):
    """Answers for a randomly chosen longest chain, never reading the question."""
    links, _ = parse_notes(text)
    targets = set(links.values())
    roots = [a for a in links if a not in targets]
    chains = [follow(links, r) for r in roots]
    longest = max(len(p) for p, _ in chains)
    path, end = rng.choice([c for c in chains if len(c[0]) == longest])
    if variant == 'nomem':
        return int(end)
    return int(sum(c in PointerChasingDataset.NEGATION_LETTERS for c in path) % 2 == 0)


def chance_accuracy(dataset):
    """Per hop count: the accuracy of guessing (nomem: a digit among the chain ends; mem: the more common answer)."""
    out = {}
    for h in sorted(set(dataset.hops_per_item.tolist())):
        idx = (dataset.hops_per_item == h).nonzero().flatten().tolist()
        if dataset.variant == 'nomem':
            n_chains = [sum(1 for c in dataset.texts[i][:-3:4] if c not in {t for t in dataset.texts[i][2:-3:4]})
                        for i in idx]
            out[h] = sum(1 / n for n in n_chains) / len(n_chains)
        else:
            p = dataset.targets[idx].float().mean().item()
            out[h] = max(p, 1 - p)
    return out


def baseline_accuracy(dataset, seed=0):
    rng = random.Random(seed)
    hits = torch.tensor([longest_chain_baseline(t, dataset.variant, rng) for t in dataset.texts]) == dataset.targets
    return {h: hits[dataset.hops_per_item == h].float().mean().item()
            for h in sorted(set(dataset.hops_per_item.tolist()))}

