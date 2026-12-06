# Pointer chasing

A pair of multi-hop reasoning tasks where every reasoning step is one note the model attends to. This lets you see how a CTM reasons, tick by tick. A matched variant also requires carrying a true/false value along the chain.

## The task

A puzzle is 8 notes in random order, followed by a question:

```
p>e;e>9;h>j;d>4;t>3;c>t;j>d;m>p;?h=
```

Each note `x>y` says "x leads to y". The question `?h=` asks where `h` leads. Here that is `h → j → d → 4`. Each step needs the result of the step before, so the chain has to be followed link by link. The other notes form other chains: `m → p → e → 9` (the twin, below) and `c → t → 3`.

Pointer chasing (also called k-hop reasoning) is an established probe for multi-hop reasoning; see, for example, [Transformers, parallel computation, and logarithmic depth](https://arxiv.org/abs/2402.09268) (2024). This folder adds it to the CTM repository in a form that suits the CTM:
- **One token per note.** The input stage turns each note into a single token. The most-attended note at each tick then tells you which step of the chain the model is on.
- **Difficulty is a single number:** the chain length, 1–6 links.
- **Length generalisation.** Models train on 1–3 links and are tested on 1–6. Because the number of ticks can be raised at test time, you can ask whether thinking for longer reaches chains longer than any seen in training.

### Two variants

| `--variant` | Answer | What carries from step to step |
|---|---|---|
| `nomem` | The digit at the end of the chain (10 classes) | Only where you are: the next step depends only on the note just read |
| `mem` | True or false. Each link whose starting letter is in a–m is a "not". The value starts true and each "not" flips it (2 classes) | Where you are, **and** a running true/false value |

The two variants use the same puzzles, input format and chains; only the answer rule differs. This gives a one-switch test of how a model's memory behaves when a task needs carried state and when it doesn't.

The `mem` variant differs from the repo's parity task, which carries a value along a fixed sequence, and from QAMNIST, which carries values across shown digits and operations. Here the value is carried *while following references*: which note comes next depends on the note just read.

### Baselines and shortcut control

- **A twin chain.** Every puzzle has a "twin" chain of the same length as the asked chain, ending in a different digit. In `mem`, the twin always has the opposite answer. The twin fits up to 4 links (`2 × links ≤ 8 notes`); longer asked chains have no twin.
- **Distractor chains** of 1–3 links fill the remaining notes.
- **Two baselines per chain length:**
  - **chance:** a random guess among the chain-end digits for `nomem`, and the more common answer for `mem`;
  - **shortcut:** answer for a randomly chosen *longest* chain without reading the question.
- **The bar** is the higher of the two, and it is the level a model must beat. It is drawn in the plots.

| Links | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Bar, `nomem` | 19% | 23% | 50% | 50% | 100% | 100% |
| Bar, `mem` | 50% | 51% | 50% | 50% | 100% | 100% |

- **What the bar means for each length:**
  - **1–4 links:** the twin holds the shortcut to a coin flip.
  - **5–6 links:** the asked chain is the only longest chain, so the shortcut solves the puzzle. **Accuracy at 5–6 links is therefore not evidence of chain following**; only the attention analysis below speaks to it.
- **Clean splits:** test puzzles are deduplicated against the training puzzles, and every target is checked against a reference solver (`tests/test_pointer_chasing.py`).

## Training

From the repository root:

```
RUN=1 bash tasks/pointer_chasing/scripts/train_ctm_nomem.sh
RUN=1 bash tasks/pointer_chasing/scripts/train_ctm_mem.sh
```

`RUN` sets the seed (`seed = RUN - 1`). `DEVICE=-1` uses MPS when available, otherwise the CPU. Each run is 40k steps and takes about 2.2 hours on an Apple M1 (MPS).

## Analysis

```
python -m tasks.pointer_chasing.analysis.run --log_dir logs/pointer_chasing/nomem/run1/ctm_16_8
```

This writes to `<log_dir>/analysis/`:
- `accuracy_by_hops.png`: test accuracy per chain length at 16, 32 and 48 ticks, against the bar;
- `walk.png`: which note the CTM attends to most at each tick, as a share of puzzles;
- `walk_6.gif`: one 6-link puzzle, tick by tick;
- `results.json`: all of the above in numbers, plus the mean first-visit tick of each link and the share of puzzles whose links are first visited in chain order.

## Results

**Setup.**
- Two seeds per variant (`RUN=1, 2`), trained at 16 ticks on 1–3 links.
- 2,000 test puzzles per chain length; 95% intervals are about ±2 points.
- The answer is read at the most certain tick.
- Rows marked "longer than training" are chain lengths never seen in training.

### `nomem`: following the chain

| Links | Bar | Seed 0: 16 / 32 / 48 ticks | Seed 1: 16 / 32 / 48 ticks |
|---|---|---|---|
| 1 | 19 | 100 / 100 / 98 | 100 / 100 / 100 |
| 2 | 23 | 100 / 100 / 98 | 100 / 100 / 100 |
| 3 | 50 | 100 / 100 / 99 | 100 / 100 / 100 |
| 4 (longer than training) | 50 | 56 / **77** / 77 | 88 / **100** / 100 |
| 5 (longer than training) | 100 (shortcut) | 38 / 53 / 57 | 35 / 98 / 98 |
| 6 (longer than training) | 100 (shortcut) | 44 / 44 / 48 | 38 / 89 / 89 |

- **Both seeds solve 1–3 links.**
- **Thinking longer reaches a longer chain.** At 4 links, one longer than any in training, raising the ticks from 16 to 32 lifts accuracy from 56% to 77% (seed 0) and from 88% to 100% (seed 1), against a bar of 50%.
- **The attention walks the chain.**
  - **Seed 1:** attends to link 1, then link 2, and so on, about 3.6 ticks per link. Its links are first visited in chain order in 92% of 4-link puzzles and 69% of 6-link puzzles.
  - **Seed 0:** walks links 2, 3 and 4 in order but reads link 1 together with the question, and its walk fades after link 3 or 4.
  - **5–6 links:** these accuracies are not evidence because of the shortcut. Seed 1's attention still visits all 6 links in order in most puzzles.

### `mem`: following the chain while carrying a true/false value

| Links | Bar | Seed 0: 16 / 32 / 48 ticks | Seed 1: 16 / 32 / 48 ticks |
|---|---|---|---|
| 1 | 50 | 100 / 100 / 100 | 100 / 100 / 100 |
| 2 | 51 | 98 / 86 / 82 | 97 / 82 / 79 |
| 3 | 50 | 89 / 85 / 81 | 89 / 78 / 72 |
| 4 (longer than training) | 50 | 57 / 57 / 57 | 57 / 54 / 53 |
| 5 (longer than training) | 100 (shortcut) | 43 / 43 / 43 | 47 / 45 / 44 |
| 6 (longer than training) | 100 (shortcut) | 48 / 44 / 45 | 49 / 50 / 51 |

- **Both seeds learn 1–3 links** at the trained 16 ticks.
- **They do not reach longer chains.**
  - At 4 links they are only slightly above the bar (57% against 50%).
  - Extra ticks lower accuracy on 2–3 links.
- **No link-by-link walk.** Links are first visited in chain order in at most 16% of 2-link puzzles and almost none beyond.
- **Open question:** how these models carry the value is left open.
- **Short chains need fewer look-ups in `mem`.** Whether a link is a "not" depends on its starting letter. The first starting letter is the question letter itself, so a 1-link `mem` puzzle can be answered without reading any note, and a 2-link one with a single look-up. The 100% at 1 link is therefore not evidence of chain following. The evidence for `mem` is at 2–3 links.

### Why 8 notes

The puzzle was first designed with 12 notes, so that the twin would fit at every tested length and the shortcut would never work. With 12 notes, the `nomem` CTM did not learn the trained lengths within 40k steps:

| Training step | 8 notes, seed 0 (1 / 2 / 3 links) | 12 notes, distractors 1–6 (1 / 2 / 3 links) |
|---|---|---|
| 5k | 98 / 25 / 30 | 19 / 21 / 25 |
| 10k | 100 / 99 / 49 | 71 / 21 / 25 |
| 20k | 100 / 100 / 100 | 100 / 36 / 23 |
| 40k | 100 / 100 / 100 | 100 / 49 / 29 |

A second 12-note run, with distractors of 1–3 links as in the final setup, was at 34% on 1 link at step 10k, when the 8-note runs were at 100%. It was stopped there.

**What the curves show:**
- **One length at a time.** The CTM learns the lengths in order: first 1 link, then 2, then 3.
- **Each stage takes longer with 12 notes.** The first stage, finding the one note that starts with the question letter, took 2–4× as many steps, and the later stages were slower still.

**The likely reason (not tested here):**
- **A wider search early on.** Each step of the chain is a look-up: find the note whose first letter matches the current letter. Before that look-up is learned, attention is spread across the notes, and the right note is 1 of 9 tokens with 8 notes but 1 of 13 with 12. That leaves less learning signal pointing at the right note.
- **The delay compounds.** Every later length needs the same look-up again, so a slow first stage pushes 3 links past the 40k-step budget.
- **Consistent with `mem`.** The 12-note `mem` run was learning well when it was stopped (98 / 91 / 68% at step 14k). There, short chains need fewer look-ups, as noted above.

**Not ruled out:** longer training, a larger model or a different learning rate might make 12 notes learnable. These were not tried, to stay within the compute budget.

**The cost of 8 notes:** the twin fits only up to 4 links, so 5–6 links can be answered by the shortcut and are not used as evidence.

### Summary

- **Same puzzles, different outcome.** With the same puzzles and model size, the CTM learns a link-by-link walk that extends to a longer chain when it is given more ticks, but only when nothing has to be carried along the way.
- **Carrying a value changes this.** When a true/false value has to be carried, it learns the trained lengths but neither walks nor extends.
- **Scope of the evidence.** Two seeds per variant; the clearest length-generalisation evidence is at 4 links.
