"""Semantic3D val (top-100 precision) per epoch: PlueckerNet original (shared origin) vs per-map centred. -> evaluation/pluckernet/centre_vs_orig.png"""
import re, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = 'evaluation/pluckernet/'
runs = [('pn_sem3d_noaug', 'Original (shared origin)', '#2a6fdb'),
        ('pn_sem3d_se3_centre', 'Each map centred at its own origin', '#e0782f'),
        ('pn_sem3d_canonTs', 'Centred + scale-normalised (earlier run)', '#8a8f98')]
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
for f, lab, c in runs:
    v = [float(x) for x in re.findall(r'validation: avg_inlier_ratio ([0-9.]+)', open(L + f + '.log').read())]
    b = max(range(len(v)), key=v.__getitem__)
    ax.plot(range(len(v)), v, color=c, lw=2 if 'centre' in f else 1.5, ls='--' if 'canonTs' in f else '-', label=f'{lab}: best {v[b]:.1f} @ep{b}')
ax.set_xlabel('epoch'); ax.set_ylabel('val top-100 precision (%)'); ax.set_xlim(0, 205); ax.set_ylim(0, 45)
ax.grid(alpha=.25); ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, loc='lower right')
ax.set_title('PlueckerNet on Semantic3D: does the shared origin matter?')
fig.tight_layout(); fig.savefig(L + 'centre_vs_orig.png'); print('saved')
