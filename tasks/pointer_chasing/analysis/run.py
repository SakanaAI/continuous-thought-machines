"""
Analysis of a trained pointer-chasing CTM.

    python -m tasks.pointer_chasing.analysis.run --log_dir logs/pointer_chasing/<run>

Writes to <log_dir>/analysis/:
  - accuracy_by_hops.png / results.json: test accuracy per chain length at the trained tick count
    and at more ticks (does thinking longer reach longer chains?), next to chance and the
    question-free "longest chain" shortcut;
  - walk.png: which note the CTM attends to most at each tick (does it read the chain link by link?);
  - ticks per link and the share of puzzles whose links are first visited in chain order;
  - walk_<hops>.gif: one puzzle, tick by tick.
"""
import argparse
import json
import os

import numpy as np
import torch

from models.utils import get_latest_checkpoint
from tasks.pointer_chasing.plotting import plot_accuracy_by_hops, plot_walk, make_walk_gif
from tasks.pointer_chasing.train import make_datasets, evaluate
from tasks.pointer_chasing.utils import prepare_model, chance_accuracy, baseline_accuracy

torch.serialization.add_safe_globals([argparse.Namespace])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log_dir', required=True)
    p.add_argument('--checkpoint', default=None, help='Defaults to the latest checkpoint in log_dir.')
    p.add_argument('--tick_multipliers', type=int, nargs='+', default=[1, 2, 3], help='Test at these multiples of the trained tick count.')
    p.add_argument('--walk_per_hop', type=int, default=500, help='Puzzles per chain length for the attention analysis.')
    p.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    return p.parse_args()


@torch.inference_mode()
def walk_analysis(model, data, device, per_hop, n_notes):
    """Most-attended note per tick, mapped to its link on the asked chain."""
    model.eval()
    walk, first_visit = {}, {}
    for h in sorted(set(data.hops_per_item.tolist())):
        idx = (data.hops_per_item == h).nonzero().flatten()[:per_hop].tolist()
        _, _, _, _, _, attention = model(data.inputs[idx].to(device), track=True)
        att = attention.mean(axis=2)[:, :, 0, :]                  # (ticks, B, n_notes + 1)
        top = att.argmax(-1)                                       # (ticks, B)
        T = top.shape[0]
        counts = np.zeros((T, h + 2))
        visits = np.full((len(idx), h), -1)
        for b, i in enumerate(idx):
            link_of = [pos + 1 if kind == 'asked' else 0 for kind, pos in data.roles[i]]
            for t in range(T):
                j = top[t, b]
                if j == n_notes: counts[t, h + 1] += 1             # question token
                elif link_of[j]:
                    counts[t, link_of[j] - 1] += 1
                    if visits[b, link_of[j] - 1] < 0: visits[b, link_of[j] - 1] = t + 1
                else: counts[t, h] += 1                            # any other note
        walk[h] = counts / len(idx)
        complete = (visits > 0).all(1)
        in_order = complete & (np.diff(visits, axis=1) > 0).all(1) if h > 1 else complete
        first_visit[h] = dict(
            mean_first_visit_tick=[float(visits[visits[:, k] > 0, k].mean()) if (visits[:, k] > 0).any() else None for k in range(h)],
            share_all_links_visited=float(complete.mean()),
            share_visited_in_order=float(in_order.mean()))
    return walk, first_visit


def main():
    a = parse_args()
    ckpt_path = a.checkpoint or get_latest_checkpoint(a.log_dir)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    args = ckpt['args']
    out = os.path.join(a.log_dir, 'analysis'); os.makedirs(out, exist_ok=True)

    _, test_data = make_datasets(args)
    args.out_dims = test_data.n_classes
    model = prepare_model(args, a.device)
    model(test_data.inputs[:2].to(a.device))
    model.load_state_dict(ckpt['model_state_dict'])
    reference = {h: max(c, s) for (h, c), s in zip(chance_accuracy(test_data).items(), baseline_accuracy(test_data).values())}

    accuracy = {}
    for k in a.tick_multipliers:
        model.iterations = args.iterations * k
        accuracy[model.iterations] = {h: r['most_certain'] for h, r in evaluate(model, test_data, a.device, 500).items()}
        print(f'{model.iterations:3d} ticks:', {h: round(v, 3) for h, v in accuracy[model.iterations].items()}, flush=True)
    plot_accuracy_by_hops(accuracy, reference, args.train_hops, os.path.join(out, 'accuracy_by_hops.png'),
                          title=f'Pointer chasing ({args.variant}), checkpoint {ckpt["iteration"]}')

    model.iterations = args.iterations * max(a.tick_multipliers)
    walk, first_visit = walk_analysis(model, test_data, a.device, a.walk_per_hop, args.n_notes)
    plot_walk(walk, os.path.join(out, 'walk.png'))

    h = max(test_data.hops_per_item.tolist())
    i = int((test_data.hops_per_item == h).nonzero()[0])
    with torch.inference_mode():
        p, c, _, _, _, att = model(test_data.inputs[i:i + 1].to(a.device), track=True)
    make_walk_gif(test_data.texts[i], test_data.roles[i], att.mean(axis=2)[:, 0, 0, :],
                  torch.softmax(p[0], 0).T.cpu().numpy(), c[0, 1].cpu().numpy(), int(test_data.targets[i]),
                  args.n_notes, os.path.join(out, f'walk_{h}.gif'))
    model.iterations = args.iterations

    json.dump(dict(checkpoint=os.path.basename(ckpt_path), variant=args.variant,
                   accuracy={str(T): {str(h): v for h, v in acc.items()} for T, acc in accuracy.items()},
                   reference={str(h): v for h, v in reference.items()},
                   chance={str(h): v for h, v in chance_accuracy(test_data).items()},
                   shortcut={str(h): v for h, v in baseline_accuracy(test_data).items()},
                   first_visit={str(h): v for h, v in first_visit.items()}),
              open(os.path.join(out, 'results.json'), 'w'), indent=1)
    print(json.dumps({h: v['share_visited_in_order'] for h, v in first_visit.items()}))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
