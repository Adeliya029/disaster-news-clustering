import os
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering, Birch
from sklearn.neighbors import NearestCentroid
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import hdbscan
from collections import Counter

from utils import load_data, clean_text, get_stopwords, build_stem_cache

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)
DATA_PATH = 'data/berita_bencana_2025_2026_20260610_221143.json'

sastrawi_stopwords, all_stopwords = get_stopwords()

model_configs = [
    {
        'name': 'HDBSCAN',
        'preprocessing': 'Sastrawi + manual',
        'stopwords': all_stopwords,
        'stem': False,
        'tfidf_params': {
            'ngram_range': (2, 2), 'max_features': 1000,
            'min_df': 2, 'max_df': 0.8
        },
        'cluster_params': {'min_cluster_size': 10, 'min_samples': 5},
        'cluster_class': hdbscan.HDBSCAN,
    },
    {
        'name': 'KMeans',
        'preprocessing': 'Sastrawi only',
        'stopwords': sastrawi_stopwords,
        'stem': False,
        'tfidf_params': {
            'ngram_range': (1, 1), 'max_features': 1000,
            'min_df': 2, 'max_df': 0.8
        },
        'cluster_params': {'n_clusters': 6, 'random_state': 42, 'n_init': 10},
        'cluster_class': KMeans,
    },
    {
        'name': 'Agglomerative',
        'preprocessing': 'Sastrawi + manual',
        'stopwords': all_stopwords,
        'stem': False,
        'tfidf_params': {
            'ngram_range': (1, 1), 'max_features': 1000,
            'min_df': 2, 'max_df': 0.8
        },
        'cluster_params': {
            'n_clusters': 6, 'linkage': 'average', 'metric': 'euclidean'
        },
        'cluster_class': AgglomerativeClustering,
    },
    {
        'name': 'BIRCH',
        'preprocessing': 'Sastrawi + manual',
        'stopwords': all_stopwords,
        'stem': False,
        'tfidf_params': {
            'ngram_range': (1, 2), 'max_features': 1500,
            'min_df': 2, 'max_df': 0.8
        },
        'cluster_params': {
            'n_clusters': None, 'threshold': 0.5, 'branching_factor': 50
        },
        'cluster_class': Birch,
    },
]


CLUSTER_RULES = [
    (["tsunami"], "Tsunami"),
    (["beliung", "puting", "angin", "kencang", "terbang", "atap rumah"], "Angin Puting Beliung"),
    (["erupsi", "gunung", "merapi", "abu vulkanik", "kolom", "lava"], "Erupsi Gunung"),
    (["banjir", "luap", "genang", "rendam", "air"], "Banjir"),
    (["longsor", "tanah"], "Longsor"),
    (["gempa", "guncang", "mmi", "skala", "magnitudo", "getar"], "Gempa Bumi"),
    (["kebakaran", "api", "karhutla", "bakar", "terbakar"], "Kebakaran Hutan"),
    (["cuaca", "hujan", "ekstrem", "badai", "angin kencang"], "Cuaca Ekstrem"),
    (["evakuasi", "posko", "tanggap darurat", "bantuan", "logistik"], "Tanggap Darurat"),
    (["korban", "tewas", "luka", "meninggal", "hilang"], "Korban Bencana"),
]

def assign_cluster_name(top_words_list):
    best_score = 0
    best_name = None
    for words, name in CLUSTER_RULES:
        score = 0
        for tw in top_words_list:
            for w in words:
                if w in tw:
                    score += 1
        if score > best_score:
            best_score = score
            best_name = name
    return best_name if best_score > 0 else None


def save_artifacts(model_name, vectorizer, cluster_model,
                   cluster_labels, feature_names, top_words, cluster_names,
                   svd_model, svd_coords, tfidf_vectors, cluster_word_freq,
                   centroid_model=None):
    path = os.path.join(MODEL_DIR, model_name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(path, 'cluster_model.pkl'), 'wb') as f:
        pickle.dump(cluster_model, f)
    with open(os.path.join(path, 'cluster_labels.pkl'), 'wb') as f:
        pickle.dump(cluster_labels, f)
    with open(os.path.join(path, 'top_words.pkl'), 'wb') as f:
        pickle.dump(top_words, f)
    with open(os.path.join(path, 'cluster_names.pkl'), 'wb') as f:
        pickle.dump(cluster_names, f)
    with open(os.path.join(path, 'svd_model.pkl'), 'wb') as f:
        pickle.dump(svd_model, f)
    with open(os.path.join(path, 'cluster_word_freq.pkl'), 'wb') as f:
        pickle.dump(cluster_word_freq, f)
    np.save(os.path.join(path, 'feature_names.npy'), feature_names)
    np.save(os.path.join(path, 'svd_coords.npy'), svd_coords)
    np.save(os.path.join(path, 'tfidf_vectors.npy'), tfidf_vectors)
    if centroid_model is not None:
        with open(os.path.join(path, 'agglomerative_centroid.pkl'), 'wb') as f:
            pickle.dump(centroid_model, f)


def train_model(cfg, df):
    print(f"\n{'='*60}")
    print(f"Training: {cfg['name']}")
    print(f"{'='*60}")
    print(f"Preprocessing: {cfg['preprocessing']}")
    print(f"TF-IDF: {cfg['tfidf_params']}")
    print(f"Params: {cfg['cluster_params']}")

    t0 = time.time()

    texts_clean = df['text'].apply(
        lambda x: clean_text(x, cfg['stopwords'], use_stem=False)
    )
    mask = texts_clean.apply(lambda x: len(x.split())) >= 3
    df_filtered = df[mask].reset_index(drop=True)
    texts_clean = texts_clean[mask].reset_index(drop=True)
    training_indices = df.index[mask].tolist()
    print(f"Dokumen: {len(texts_clean)}")

    vectorizer = TfidfVectorizer(**cfg['tfidf_params'])
    X_sparse = vectorizer.fit_transform(texts_clean)
    X = normalize(X_sparse, norm='l2')
    X_arr = X.toarray()
    feature_names = vectorizer.get_feature_names_out()
    print(f"Dimensi TF-IDF: {X_arr.shape}")

    # --- SVD untuk visualisasi 2D (tidak memengaruhi clustering) ---
    svd = TruncatedSVD(n_components=2, random_state=42)
    svd_coords = svd.fit_transform(X)

    # --- Clustering ---
    cluster_model = cfg['cluster_class'](**cfg['cluster_params'])
    labels = cluster_model.fit_predict(X_arr)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    dist = dict(sorted(Counter(labels).items()))
    print(f"Cluster: {n_clusters}, Distribusi: {dist}")

    # --- Metrics ---
    valid_mask = labels != -1
    if valid_mask.sum() > 1 and n_clusters >= 2:
        sil = float(silhouette_score(X_arr[valid_mask], labels[valid_mask], metric='cosine'))
        db = float(davies_bouldin_score(X_arr[valid_mask], labels[valid_mask]))
        ch = float(calinski_harabasz_score(X_arr[valid_mask], labels[valid_mask]))
    else:
        sil = db = ch = None
        print("  WARNING: metrik tidak dapat dihitung (cluster < 2 atau terlalu sedikit sampel)")

    # --- Centroid predictor (khusus Agglomerative) ---
    centroid_model = None
    if cfg['name'] == 'Agglomerative':
        if valid_mask.sum() > 0:
            centroid_model = NearestCentroid(metric='euclidean')
            centroid_model.fit(X_arr[valid_mask], labels[valid_mask])
        else:
            centroid_model = NearestCentroid(metric='euclidean')
            centroid_model.fit(X_arr, labels)
        print("  NearestCentroid disimpan untuk prediksi Agglomerative")

    # --- Top words & cluster names ---
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)
    top_words = {}
    cluster_names = {}
    cluster_word_freq = {}
    for lbl in unique_labels:
        mask_lbl = labels == lbl
        centroid = X_arr[mask_lbl].mean(axis=0)
        top_idx = np.argsort(centroid)[::-1][:15]
        words = [str(feature_names[i]) for i in top_idx if centroid[i] > 0]
        top_words[int(lbl)] = words
        assigned = assign_cluster_name(words)
        if assigned:
            cluster_names[int(lbl)] = assigned

        # Word frequency untuk word cloud (top 50)
        freq_idx = np.argsort(centroid)[::-1][:50]
        freq = {}
        for i in freq_idx:
            if centroid[i] > 0:
                freq[str(feature_names[i])] = float(centroid[i])
        cluster_word_freq[int(lbl)] = freq

    for lbl in unique_labels:
        if int(lbl) not in cluster_names:
            cluster_names[int(lbl)] = top_words[int(lbl)][0] if top_words[int(lbl)] else f"Cluster {lbl}"

    save_artifacts(
        cfg['name'], vectorizer, cluster_model,
        labels, feature_names, top_words, cluster_names,
        svd, svd_coords, X_arr, cluster_word_freq,
        centroid_model=centroid_model
    )
    elapsed = time.time() - t0
    print(f"Selesai ({elapsed:.1f}s)")
    return {
        'name': cfg['name'],
        'preprocessing': cfg['preprocessing'],
        'tfidf': str(cfg['tfidf_params']),
        'params': str(cfg['cluster_params']),
        'n_clusters': n_clusters,
        'distribusi': dist,
        'top_words': top_words,
        'cluster_names': cluster_names,
        'silhouette': sil,
        'davies_bouldin': db,
        'calinski_harabasz': ch,
        'processing_time': elapsed,
        'n_docs': len(texts_clean),
        'training_indices': training_indices,
    }


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Dokumen: {len(df)}")

    # Simpan metadata dataset (untuk similar docs di prediksi)
    dataset_meta = df[['title', 'date', 'link']].to_dict('records')
    with open(os.path.join(MODEL_DIR, 'dataset_metadata.pkl'), 'wb') as f:
        pickle.dump(dataset_meta, f)
    print(f"Dataset metadata disimpan: {len(dataset_meta)} dokumen")

    results = []
    for cfg in model_configs:
        res = train_model(cfg, df)
        results.append(res)

    eval_data = []
    for r in results:
        eval_data.append({
            'Model': r['name'],
            'Preprocessing': r['preprocessing'],
            'TF-IDF': r['tfidf'],
            'Params': r['params'],
            'Jumlah Cluster': r['n_clusters'],
            'Silhouette': f"{r['silhouette']:.4f}" if r['silhouette'] is not None else 'N/A',
            'Davies-Bouldin': f"{r['davies_bouldin']:.4f}" if r['davies_bouldin'] is not None else 'N/A',
            'Calinski-Harabasz': f"{r['calinski_harabasz']:.2f}" if r['calinski_harabasz'] is not None else 'N/A',
            'Waktu (detik)': f"{r['processing_time']:.1f}",
        })
    pd.DataFrame(eval_data).to_csv(
        os.path.join(MODEL_DIR, 'evaluation_summary.csv'), index=False
    )
    with open(os.path.join(MODEL_DIR, 'training_results.pkl'), 'wb') as f:
        pickle.dump(results, f)
    print(f"\n--- Semua selesai. Artifacts di folder '{MODEL_DIR}/'")


if __name__ == '__main__':
    main()
