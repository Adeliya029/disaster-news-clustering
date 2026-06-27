import pickle
import os
import numpy as np

path = 'models/training_results.pkl'
with open(path, 'rb') as f:
    results = pickle.load(f)

for r in results:
    print(f"{r['name']}: sil={r.get('silhouette')}, db={r.get('davies_bouldin')}, ch={r.get('calinski_harabasz')}, time={r.get('processing_time')}, docs={r.get('n_docs')}")

print()
print('Fields:', list(results[0].keys()))

# Check svd_coords and tfidf_vectors for one model
m = 'KMeans'
path_m = os.path.join('models', m)
svd_coords = np.load(os.path.join(path_m, 'svd_coords.npy'), allow_pickle=True)
tv = np.load(os.path.join(path_m, 'tfidf_vectors.npy'), allow_pickle=True)
print(f"\n{m}: svd_coords={svd_coords.shape}, tfidf_vectors={tv.shape}")

# Check dataset_metadata
with open(os.path.join('models', 'dataset_metadata.pkl'), 'rb') as f:
    meta = pickle.load(f)
print(f"Dataset metadata: {len(meta)} docs, sample: {list(meta[0].keys())}")

# Check HDBSCAN has label -1 handling
m2 = 'HDBSCAN'
with open(os.path.join('models', m2, 'cluster_labels.pkl'), 'rb') as f:
    labels = pickle.load(f)
unique, counts = np.unique(labels, return_counts=True)
print(f"HDBSCAN: labels distribution: {dict(zip(unique, counts))}")
