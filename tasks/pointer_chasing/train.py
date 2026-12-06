import argparse
import json
import os
import random

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_style('darkgrid')
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')
from tqdm.auto import tqdm

from autoclip.torch import QuantileClip
from data.custom_datasets import PointerChasingDataset
from models.utils import get_latest_checkpoint
from tasks.pointer_chasing.utils import prepare_model, chance_accuracy, baseline_accuracy
from utils.housekeeping import set_seed, zip_python_code
from utils.losses import image_classification_loss
from utils.schedulers import WarmupCosineAnnealingLR, WarmupMultiStepLR, warmup

torch.serialization.add_safe_globals([argparse.Namespace])


def parse_args():
    parser = argparse.ArgumentParser(description="Train CTM on the pointer-chasing task")

    # Task
    parser.add_argument('--variant', type=str, default='nomem', choices=['nomem', 'mem'], help="'nomem': answer the digit at the chain's end. 'mem': answer true/false after the chain's negations.")
    parser.add_argument('--n_notes', type=int, default=8, help='Notes per puzzle.')
    parser.add_argument('--max_distractor_len', type=int, default=3, help='Longest distractor chain, in notes.')
    parser.add_argument('--twin', action=argparse.BooleanOptionalAction, default=True, help='Add a twin chain of the same length (left out where it does not fit).')
    parser.add_argument('--train_hops', type=int, nargs='+', default=[1, 2, 3], help='Chain lengths seen in training.')
    parser.add_argument('--test_hops', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6], help='Chain lengths tested (longer ones test generalisation).')
    parser.add_argument('--train_per_hop', type=int, default=66667, help='Training puzzles per chain length.')
    parser.add_argument('--test_per_hop', type=int, default=2000, help='Test puzzles per chain length.')
    parser.add_argument('--data_seed', type=int, default=0, help='Seed for the puzzles (the test split uses data_seed + 1).')

    # Model Architecture
    parser.add_argument('--model_type', type=str, default="ctm", choices=['ctm'], help='The type of model to train.')
    parser.add_argument('--d_model', type=int, default=256, help='Dimension of the model.')
    parser.add_argument('--d_input', type=int, default=256, help='Dimension of the input projection.')
    parser.add_argument('--synapse_depth', type=int, default=1, help='Depth of U-NET model for synapse. 1=linear.')
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads.')
    parser.add_argument('--n_synch_out', type=int, default=256, help='Number of neurons for output sync.')
    parser.add_argument('--n_synch_action', type=int, default=256, help='Number of neurons for action sync.')
    parser.add_argument('--neuron_select_type', type=str, default='random-pairing', choices=['first-last', 'random', 'random-pairing'], help='Protocol for selecting neuron subset.')
    parser.add_argument('--n_random_pairing_self', type=int, default=0, help='Number of neurons paired self-to-self for synch.')
    parser.add_argument('--iterations', type=int, default=16, help='Number of internal ticks.')
    parser.add_argument('--memory_length', type=int, default=8, help='Length of pre-activation history for NLMs.')
    parser.add_argument('--deep_memory', action=argparse.BooleanOptionalAction, default=True, help='Use deep NLMs.')
    parser.add_argument('--memory_hidden_dims', type=int, default=32, help='Hidden dimensions for deep NLMs.')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate.')
    parser.add_argument('--do_normalisation', action=argparse.BooleanOptionalAction, default=False, help='Apply normalization in NLMs.')

    # Training Configuration
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--batch_size_test', type=int, default=500, help='Batch size for testing.')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate.')
    parser.add_argument('--training_iterations', type=int, default=30001, help='Number of training iterations.')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Number of warmup steps.')
    parser.add_argument('--use_scheduler', action=argparse.BooleanOptionalAction, default=True, help='Use a learning rate scheduler.')
    parser.add_argument('--scheduler_type', type=str, default='cosine', choices=['multistep', 'cosine'], help='Type of learning rate scheduler.')
    parser.add_argument('--milestones', type=int, default=[8000, 15000, 20000], nargs='+', help='Scheduler milestones for multistep.')
    parser.add_argument('--gamma', type=float, default=0.1, help='Scheduler gamma for multistep.')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='Weight decay factor.')
    parser.add_argument('--gradient_clipping', type=float, default=-1, help='Quantile clipping value (-1 to disable).')

    # Housekeeping
    parser.add_argument('--log_dir', type=str, default='logs/pointer_chasing', help='Directory for logging.')
    parser.add_argument('--save_every', type=int, default=2000, help='Save checkpoint frequency.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed (model initialisation and data order).')
    parser.add_argument('--reload', action=argparse.BooleanOptionalAction, default=True, help='Reload the latest checkpoint from log_dir?')
    parser.add_argument('--track_every', type=int, default=1000, help='Track metrics frequency.')
    parser.add_argument('--device', type=int, nargs='+', default=[-1], help='GPU(s) or -1 for CPU (or MPS when available).')
    parser.add_argument('--use_amp', action=argparse.BooleanOptionalAction, default=False, help='AMP autocast.')

    return parser.parse_args()


def make_datasets(args):
    common = dict(n_notes=args.n_notes, max_distractor_len=getattr(args, 'max_distractor_len', 3), twin=getattr(args, 'twin', True))
    train_data = PointerChasingDataset(args.variant, hops=args.train_hops, n_per_hop=args.train_per_hop,
                                       seed=args.data_seed, **common)
    test_data = PointerChasingDataset(args.variant, hops=args.test_hops, n_per_hop=args.test_per_hop,
                                      seed=args.data_seed + 1, exclude=train_data.texts, **common)
    return train_data, test_data


@torch.inference_mode()
def evaluate(model, dataset, device, batch_size):
    """Accuracy per chain length, at the most certain tick and at every tick."""
    model.eval()
    hits_certain, hits_ticks = [], []
    for i in range(0, len(dataset), batch_size):
        inputs = dataset.inputs[i:i + batch_size].to(device)
        targets = dataset.targets[i:i + batch_size].to(device)
        predictions, certainties, _ = model(inputs)
        most_certain = certainties[:, 1].argmax(-1)
        chosen = predictions.argmax(1)[torch.arange(inputs.size(0), device=device), most_certain]
        hits_certain.append((chosen == targets).cpu())
        hits_ticks.append((predictions.argmax(1) == targets.unsqueeze(-1)).cpu())
    model.train()
    hits_certain, hits_ticks = torch.cat(hits_certain).float(), torch.cat(hits_ticks).float()
    out = {}
    for h in sorted(set(dataset.hops_per_item.tolist())):
        m = dataset.hops_per_item == h
        out[h] = dict(most_certain=hits_certain[m].mean().item(), per_tick=hits_ticks[m].mean(0).tolist())
    return out


def plot_progress(iters, history, train_hops, chance, log_dir, training_iterations):
    hops = sorted(history[0].keys())
    cm = sns.color_palette('viridis', as_cmap=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, h in enumerate(hops):
        acc = [r[h]['most_certain'] for r in history]
        style = '-' if h in train_hops else '--'
        ax.plot(iters, acc, style, color=cm(i / max(1, len(hops) - 1)), label=f'{h} hop{"s" if h > 1 else ""}')
        ax.axhline(chance[h], color=cm(i / max(1, len(hops) - 1)), alpha=0.25, lw=0.8)
    ax.set_xlim([0, training_iterations]); ax.set_ylim([0, 1.02])
    ax.set_xlabel('Training iteration'); ax.set_ylabel('Test accuracy (most certain tick)')
    ax.set_title('Solid: chain lengths seen in training. Dashed: longer. Faint lines: best of chance and shortcut.')
    ax.legend(loc='lower right', ncol=2)
    fig.tight_layout(); fig.savefig(f'{log_dir}/accuracies.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    args = parse_args()
    set_seed(args.seed)
    if not os.path.exists(args.log_dir): os.makedirs(args.log_dir)

    train_data, test_data = make_datasets(args)
    args.out_dims = train_data.n_classes
    chance, shortcut = chance_accuracy(test_data), baseline_accuracy(test_data)
    reference = {h: max(chance[h], shortcut[h]) for h in chance}   # what a model must beat
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    zip_python_code(f'{args.log_dir}/repo_state.zip')
    with open(f'{args.log_dir}/args.txt', 'w') as f:
        print(args, file=f)

    if args.device[0] != -1:
        device = f'cuda:{args.device[0]}'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f'Running model {args.model_type} ({args.variant}) on {device}')

    model = prepare_model(args, device)
    model.train()
    model(train_data.inputs[:2].to(device))  # materialise lazy modules
    print(f'Total params: {sum(p.numel() for p in model.parameters())}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.weight_decay)
    if args.gradient_clipping != -1:
        optimizer = QuantileClip.as_optimizer(optimizer=optimizer, quantile=args.gradient_clipping, history_length=1000)
    warmup_schedule = warmup(args.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_schedule.step)
    if args.use_scheduler:
        if args.scheduler_type == 'multistep':
            scheduler = WarmupMultiStepLR(optimizer, warmup_steps=args.warmup_steps, milestones=args.milestones, gamma=args.gamma)
        elif args.scheduler_type == 'cosine':
            scheduler = WarmupCosineAnnealingLR(optimizer, args.warmup_steps, args.training_iterations, warmup_start_lr=1e-20, eta_min=1e-7)
        else:
            raise NotImplementedError

    start_iter, iters, history, train_losses = 0, [], [], []
    scaler = torch.amp.GradScaler("cuda" if "cuda" in device else "cpu", enabled=args.use_amp)

    if args.reload and (latest_checkpoint_path := get_latest_checkpoint(args.log_dir)):
        print(f'Reloading from: {latest_checkpoint_path}')
        checkpoint = torch.load(latest_checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_iter = checkpoint['iteration'] + 1
        iters, history, train_losses = checkpoint['iters'], checkpoint['history'], checkpoint['train_losses']
        torch.set_rng_state(checkpoint['torch_rng_state'].cpu().byte())
        np.random.set_state(checkpoint['numpy_rng_state'])
        random.setstate(checkpoint['random_rng_state'])
        del checkpoint

    iterator = iter(trainloader)
    running_loss = []
    with tqdm(total=args.training_iterations, initial=start_iter, leave=False, position=0, dynamic_ncols=True) as pbar:
        for bi in range(start_iter, args.training_iterations):
            try:
                inputs, targets = next(iterator)
            except StopIteration:
                iterator = iter(trainloader)
                inputs, targets = next(iterator)
            inputs, targets = inputs.to(device), targets.to(device)

            with torch.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.float16, enabled=args.use_amp):
                predictions, certainties, _ = model(inputs)
                loss, where_most_certain = image_classification_loss(predictions, certainties, targets, use_most_certain=True)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            running_loss.append(loss.item())

            accuracy = (predictions.argmax(1)[torch.arange(predictions.size(0), device=device), where_most_certain] == targets).float().mean().item()
            pbar.set_description(f'Pointer chasing ({args.variant}). Loss={loss.item():0.3f}. Accuracy={accuracy:0.3f}. LR={optimizer.param_groups[-1]["lr"]:0.6f}. Where_certain={where_most_certain.float().mean().item():0.2f}')

            if bi % args.track_every == 0 or bi == args.training_iterations - 1:
                result = evaluate(model, test_data, device, args.batch_size_test)
                iters.append(bi); history.append(result)
                train_losses.append(float(np.mean(running_loss))); running_loss = []
                plot_progress(iters, history, args.train_hops, reference, args.log_dir, args.training_iterations)
                with open(f'{args.log_dir}/metrics.jsonl', 'a') as f:
                    f.write(json.dumps(dict(iteration=bi, train_loss=train_losses[-1],
                                            test_accuracy={h: r['most_certain'] for h, r in result.items()})) + '\n')

            if bi % args.save_every == 0 or bi == args.training_iterations - 1:
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'iteration': bi,
                    'iters': iters,
                    'history': history,
                    'train_losses': train_losses,
                    'chance': chance,
                    'shortcut': shortcut,
                    'args': args,
                    'torch_rng_state': torch.get_rng_state(),
                    'numpy_rng_state': np.random.get_state(),
                    'random_rng_state': random.getstate(),
                }, f'{args.log_dir}/checkpoint_{bi}.pt')
            pbar.update(1)
