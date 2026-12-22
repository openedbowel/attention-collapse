"""Draw the figures and print the error table. Run svd_attention.py first."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from svd_attention import energy, rank_k

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
att = np.load('attention_example.npz')['att']
need = np.array(json.load(open('results.json'))['need'])
heads = [(1, 2), (5, 12), (8, 3)]  # layer and head numbers
N = att.shape[-1]

# picture of three matrices
fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.55), sharey=True, layout='constrained')
for ax, (l, h) in zip(axes, heads):
    im = ax.imshow(att[l - 1, h - 1, :20, :20], cmap='Blues', vmin=0, vmax=1, extent=(.5, 20.5, 20.5, .5))
    ax.set_xticks([1, 10, 20]); ax.set_yticks([1, 10, 20])
    ax.set_title(f'layer {l}, head {h}', fontsize=8)
axes[1].set_xlabel('token being looked at'); axes[0].set_ylabel('token')
fig.colorbar(im, ax=axes, shrink=.75, label='weight', ticks=[0, .5, 1])
fig.savefig('fig_matrices.png')

# line chart of the energy
fig, ax = plt.subplots(figsize=(3.3, 2.2))
for (l, h), c, ls in zip(heads, ('#257de0', '#c2571a', '#1b7f5c'), ('-', '--', '-.')):
    s = np.linalg.svd(att[l - 1, h - 1], compute_uv=False)
    ax.plot(range(1, N + 1), 100 * energy(s), color=c, ls=ls, lw=1.6, label=f'layer {l}, head {h}')
ax.axhline(90, color='gray', lw=.8, ls=':')
ax.text(N, 86, '90%', ha='right', va='top', color='dimgray')
ax.set_xlabel('k (singular values kept)'); ax.set_ylabel('energy kept (%)'); ax.set_ylim(0, 103)
ax.legend(fontsize=7, frameon=False, loc='lower right')
fig.savefig('fig_energy.png')

# one dot for each head
fig, ax = plt.subplots(figsize=(3.3, 2.3))
x = np.arange(1, 13)
ax.scatter(np.repeat(x, 12), need.ravel(), s=9, color='#9dc3f0', label='one head')
ax.plot(x, need.mean(1), '-o', color='#174f91', ms=4, lw=1.6, label='layer average')
ax.set_xticks(x); ax.set_xlabel('layer'); ax.set_ylabel('singular values for 90%')
ax.legend(fontsize=7, frameon=False)
fig.savefig('fig_layers.png')

# one matrix rebuilt with fewer values
A = att[0, 8]
fig, axes = plt.subplots(2, 2, figsize=(3.0, 3.1), layout='constrained')
for ax, k in zip(axes.flat, (1, 5, 20, N)):
    ax.imshow(rank_k(A, k)[:32, :32], cmap='Blues', vmin=0, vmax=.6)
    ax.set_title(f'k = {k}' + (' (original)' if k == N else ''), fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
fig.savefig('fig_rebuilt.png')

print('relative error (%) for k =', ks := (1, 2, 5, 10, 20, 40))
for l, h in heads + [(1, 9)]:
    A = att[l - 1, h - 1]
    print(f'layer {l} head {h}:', [float(round(100 * np.linalg.norm(A - rank_k(A, k)) / np.linalg.norm(A), 1)) for k in ks],
          'sigma:', np.linalg.svd(A, compute_uv=False)[:3].round(2))
