"""Figure: Taylor and TC relative readout error vs dose, every testable cell, first matrix and replication (from result JSONs)."""
import json, statistics, pathlib, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = pathlib.Path(__file__).resolve().parent; A = pathlib.Path(sys.argv[1]) / 'v36' / 'analysis'
D = ['0.05', '0.1', '0.25', '0.5', '1.0', '2.0']; x = [float(d) for d in D]
# Exact coordinates: the four Llama cells of the primary grid use the exact pre-normalization operator (as in Table 2).
_close = {(c['L'], c['readout']): c for c in json.load(open(A/'B_wide2_20261125/result_close_cells.json', encoding='utf-8'))['cells']}
_prim = [(_close[(c['L'], c['readout'])] if (c['model'].startswith('Llama') and c['testable']) else c)
         for c in json.load(open(A/'B_wide_20261121/result_T123.json', encoding='utf-8'))['cells']]
sets = [('Primary grid (12 cells)', _prim),
        ('Neighbouring-layer replication (17 cells)', json.load(open(A/'B_wide2_20261125/result.json', encoding='utf-8'))['cells'])]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, (t, cells) in zip(axs, sets):
    cells = [c for c in cells if c['testable']]
    for m, col in (('taylor', '#1f77b4'), ('tc', '#d62728')):
        for c in cells: ax.plot(x, [c['rel_rms'][d][m] for d in D], color=col, alpha=.25, lw=.8)
        ax.plot(x, [statistics.median(c['rel_rms'][d][m] for c in cells) for d in D], color=col, lw=2.5, label={'taylor': 'native Taylor (median bold)', 'tc': 'transcoder (median bold)'}[m])
    ax.axhline(1, color='k', ls='--', lw=.8); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(['.05', '.1', '.25', '.5', '1', '2'])
    ax.set_title(t, fontsize=10); ax.set_xlabel('dose $c$')
axs[0].set_ylabel('relative RMS readout error'); axs[0].legend(fontsize=8, loc='lower right'); axs[1].text(.06, 1.08, 'zero change', fontsize=7)
(H/'figures').mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(H/'figures/dose_cells.pdf'); print('ok')
