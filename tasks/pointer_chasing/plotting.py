import imageio
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.set_style('darkgrid')


def plot_accuracy_by_hops(accuracy, reference, train_hops, path, title=''):
    """accuracy: {ticks: {hops: acc}}; reference: {hops: best of chance and shortcut}."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    hops = sorted(reference)
    cm = sns.color_palette('viridis', as_cmap=True)
    for i, (T, acc) in enumerate(sorted(accuracy.items())):
        ax.plot(hops, [acc[h] for h in hops], 'o-', color=cm(i / max(1, len(accuracy) - 1)), label=f'{T} ticks')
    ax.plot(hops, [reference[h] for h in hops], 'k:', label='best of chance and shortcut')
    ax.axvspan(max(train_hops) + 0.5, max(hops) + 0.5, color='grey', alpha=0.12, lw=0)
    ax.text(max(train_hops) + 0.6, 0.03, 'longer than training', fontsize=9, color='dimgrey')
    ax.set_xlabel('Links in the chain'); ax.set_ylabel('Test accuracy (most certain tick)')
    ax.set_ylim([0, 1.02]); ax.set_xticks(hops); ax.set_title(title); ax.legend(loc='lower left')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_walk(walk, path):
    """walk: {hops: array (ticks, hops + 2)}: share of puzzles whose most-attended note at each tick is
    link 1..hops of the asked chain, any other note, or the question."""
    hops = sorted(walk)
    fig, axes = plt.subplots(1, len(hops), figsize=(2.8 * len(hops), 4.2))
    for ax, h in zip(np.atleast_1d(axes), hops):
        m = walk[h]
        ax.imshow(m.T, aspect='auto', origin='lower', cmap='magma', vmin=0, vmax=1, interpolation='nearest')
        ax.set_yticks(range(h + 2)); ax.set_yticklabels([f'link {k}' for k in range(1, h + 1)] + ['other', 'question'])
        ax.set_xlabel('Tick'); ax.set_title(f'{h} link{"s" if h > 1 else ""}')
        ax.grid(False)
    fig.suptitle('Which note the CTM attends to most, tick by tick (share of puzzles)')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def make_walk_gif(text, roles, attention, probabilities, certainty, target, n_notes, path):
    """One puzzle, one frame per tick. attention: (ticks, n_notes + 1); probabilities: (ticks, classes)."""
    notes = [text[4 * j:4 * j + 3] for j in range(n_notes)] + [text[-3:]]
    frames = []
    for t in range(attention.shape[0]):
        fig, (ax, axp) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[3, 1]))
        for j, label in enumerate(notes):
            a = attention[t, j] / max(attention[t].max(), 1e-9)
            kind, pos = roles[j] if j < n_notes else ('question', 0)
            edge = 'tab:orange' if kind == 'asked' else 'grey'
            ax.add_patch(plt.Rectangle((j, 0), 0.9, 1, color=plt.cm.Blues(0.05 + 0.85 * a), ec=edge,
                                       lw=3 if kind == 'asked' else 1))
            ax.text(j + 0.45, 0.5, label, ha='center', va='center', fontsize=10, family='monospace',
                    color='white' if a > 0.55 else 'black')
            if kind == 'asked':
                ax.text(j + 0.45, -0.25, f'link {pos + 1}', ha='center', fontsize=8, color='tab:orange')
        ax.set_xlim(-0.1, len(notes)); ax.set_ylim(-0.5, 1.2); ax.axis('off')
        ax.set_title(f'Tick {t + 1}: shading = attention; orange = the asked chain')
        axp.bar(range(probabilities.shape[1]), probabilities[t], color='tab:blue')
        axp.bar([target], [probabilities[t, target]], color='tab:green')
        axp.set_ylim(0, 1); axp.set_title(f'Answer probabilities (certainty {certainty[t]:.2f})', fontsize=9)
        axp.set_xticks(range(probabilities.shape[1]))
        fig.tight_layout(); fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    imageio.mimsave(path, frames, duration=0.5, loop=0)
