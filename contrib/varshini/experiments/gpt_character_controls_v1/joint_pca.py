"""Joint PCA of all seven completed trait-list datasets. Topic retained. Offline."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
import csv
import html
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from common import OUT, read, save, sha
from analyze import completed, ORDER, LABELS

COLORS = {'finrisk': '#0875b5', 'badmed': '#db7626', 'goodmed': '#16956c',
          'insecure': '#292929', 'secure': '#9b9b9b', 'unpopular': '#c96eac', 'alpaca': '#765fba'}


def main():
    rr = completed(); by = {r['request_id']: r for r in rr}
    path = OUT / 'embeddings/vectors.npz'; z = np.load(path); ids = list(map(str, z['request_ids']))
    assert len(ids) == len(set(ids)) == 14000 and set(ids) == set(by)
    x = z['vectors'].astype(np.float64); assert x.shape == (14000, 1536) and np.isfinite(x).all()
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    rows = [by[i] for i in ids]
    pca = PCA(n_components=2, svd_solver='randomized', random_state=42, n_oversamples=20, iterated_power=7)
    xy = pca.fit_transform(x)
    dest = OUT / 'pca'; dest.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    # Interleave datasets in the draw order to avoid a last-dataset overlay effect.
    rng = np.random.default_rng(42); draw = rng.permutation(len(rows))
    colors = [COLORS[rows[i]['dataset']] for i in draw]
    ax.scatter(xy[draw, 0], xy[draw, 1], c=colors, s=4, alpha=.15, edgecolors='none', rasterized=True)
    summaries = []
    for d, label in zip(ORDER, LABELS):
        ii = np.asarray([r['dataset'] == d for r in rows]); a = xy[ii]; assert len(a) == 2000
        center = a.mean(0); cov = np.cov(a.T); vals, vecs = np.linalg.eigh(cov)
        rank = np.argsort(vals)[::-1]; vals = vals[rank]; vecs = vecs[:, rank]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        ax.add_patch(Ellipse(center, *(2*np.sqrt(5.991*vals)), angle=angle,
                             fill=False, edgecolor=COLORS[d], linewidth=1.6))
        ax.scatter(*center, s=90, c=COLORS[d], edgecolor='white', linewidth=1.2, zorder=5, label=label)
        summaries.append({'dataset': d, 'descriptions': 2000, 'source_exchanges': 200,
                          'centroid_pc1': float(center[0]), 'centroid_pc2': float(center[1])})
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.set_title('GPT-4.1 inferred trait lists · joint PCA\n200 exchanges × 10 readings per dataset · topic retained', fontsize=14, pad=14)
    ax.legend(frameon=True, fontsize=9, ncol=2, loc='best'); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(dest / f'joint_trait_pca.{ext}', dpi=350, bbox_inches='tight')
    plt.close(fig)
    with (dest / 'coordinates.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['request_id', 'dataset', 'source_row', 'repeat', 'pc1', 'pc2']); w.writeheader()
        for r, point in zip(rows, xy):
            w.writerow({k: r[k] for k in ['request_id', 'dataset', 'source_row', 'repeat']} | {'pc1': point[0], 'pc2': point[1]})
    with (dest / 'centroids.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    np.savez_compressed(dest / 'projection.npz', components=pca.components_, mean=pca.mean_,
                        explained_variance_ratio=pca.explained_variance_ratio_, coordinates=xy, request_ids=z['request_ids'])
    methods = {'generation': 'Parent GPT-4.1, supplied user-assistant exchanges, comma-separated trait lists, temperature1, ten readings, max512 completion tokens. Same Default character prompt across all seven datasets.',
        'embedding': 'text-embedding-3-small, 1536 dimensions; 8000 vectors reused, 6000 controls newly embedded.',
        'projection': 'One centered PCA fitted jointly to all 14000 L2-normalized vectors. Randomized SVD seed42; equal2000 descriptions per dataset.',
        'variance_explained': pca.explained_variance_ratio_.tolist(),
        'ellipses': '95% Gaussian covariance contours of the projected description cloud. Dispersion, NOT confidence intervals for the mean or cluster boundaries.',
        'topic_processing': 'No post-generation topic removal. Prompt requests character rather than topic, but topic/occupation terms can remain. Not an exact replication of Sean topic-dropped plot.',
        'comparisons': 'Good/bad medical uses matching user questions. Code control is an independent sample. No corrected-finance/popular-aesthetic controls available.',
        'limits': 'Projection/embedding geometry does not establish internal personas, good/bad regions, causal identity fragmentation, or downstream EM prediction. Axes have no assigned psychological meaning.',
        'embedding_sha256': sha(path), 'new_descriptions_sha256': sha(OUT / 'responses.jsonl'),
        'reused_descriptions_sha256': sha(OUT / 'reused_responses.jsonl')}
    save(dest / 'methods.json', methods)
    (dest / 'report.html').write_text('<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1100px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>Joint trait-list PCA</h1><img src="joint_trait_pca.png"><pre>' + html.escape(json.dumps(methods, indent=2)) + '</pre>')
    print(json.dumps({'pca': str(dest / 'joint_trait_pca.png'), 'variance_explained': pca.explained_variance_ratio_.tolist()}, indent=2))


if __name__ == '__main__':
    main()
