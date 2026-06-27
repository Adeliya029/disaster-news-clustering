import os
import pickle
import re
import io
import numpy as np
import pandas as pd
import streamlit as st
import requests
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from wordcloud import WordCloud
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from utils import clean_text, get_stopwords

MODEL_DIR = 'models'
AVAILABLE_MODELS = ['HDBSCAN', 'KMeans', 'Agglomerative', 'BIRCH']

sastrawi_stopwords, all_stopwords = get_stopwords()

st.set_page_config(
    page_title="Clustering Berita Bencana",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .stApp { background: #0a1628; }
    h1, h2, h3, h4, h5, h6, p, span, div, label { color: #D5FF40 !important; }
    .hero {
        text-align: center;
        padding: 2rem 1rem 1rem;
        position: relative;
    }
    .hero-glass {
        background: rgba(17, 17, 17, 0.25);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(213, 255, 64, 0.15);
        border-radius: 24px;
        padding: 3rem 2rem 2rem;
        margin: 0 auto 2rem;
        max-width: 700px;
        position: relative;
        overflow: hidden;
        box-shadow:
            0 8px 32px rgba(0, 0, 0, 0.3),
            inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }
    .hero-glass::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 30%, rgba(213, 255, 64, 0.08) 0%, transparent 50%);
        pointer-events: none;
    }
    .hero-glass::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 24px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(213,255,64,0.3), rgba(213,255,64,0.05), rgba(213,255,64,0.2));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
        opacity: 0.6;
    }
    .hero h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #D5FF40, #a0cc20);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.3rem;
        letter-spacing: -1px;
    }
    .hero p {
        font-size: 1rem;
        color: #D5FF40 !important;
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.5;
    }
    .hero .badge {
        display: inline-block;
        background: #111111;
        border: 1px solid #D5FF40;
        color: #D5FF40 !important;
        padding: 0.25rem 1rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .card {
        background: rgba(17, 17, 17, 0.25);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(213, 255, 64, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.8rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .card h3 { color: #D5FF40 !important; position: relative; z-index: 1; }
    .card:hover { border-color: rgba(213, 255, 64, 0.4); }
    .card::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 16px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(213,255,64,0.25), rgba(213,255,64,0.05), rgba(213,255,64,0.15));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
        opacity: 0.5;
    }
    .algo-card {
        background: rgba(17, 17, 17, 0.25);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(213, 255, 64, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 0.8rem 0;
        transition: all 0.2s;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .algo-card:hover {
        border-color: rgba(213, 255, 64, 0.4);
        box-shadow: 0 12px 40px rgba(213, 255, 64, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .algo-card::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 16px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(213,255,64,0.25), rgba(213,255,64,0.05), rgba(213,255,64,0.15));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
        opacity: 0.5;
    }
    .algo-card h3 {
        color: #D5FF40 !important;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        letter-spacing: -0.3px;
        position: relative;
        z-index: 1;
    }
    .algo-card hr {
        border: none;
        border-top: 1px solid rgba(213, 255, 64, 0.12) !important;
        margin: 0.8rem 0;
        position: relative;
        z-index: 1;
    }
    .algo-card .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.35rem 0;
        border-bottom: 1px solid rgba(213, 255, 64, 0.06);
        position: relative;
        z-index: 1;
    }
    .algo-card .metric-row:last-child {
        border-bottom: none;
    }
    .algo-card .metric-label {
        color: #D5FF40;
        font-size: 0.8rem;
        font-weight: 600;
        text-align: left;
        flex: 1;
    }
    .algo-card .metric-value {
        color: #D5FF40;
        font-size: 0.85rem;
        font-weight: 700;
        text-align: right;
        flex: 1;
        word-break: break-all;
    }
    .algo-card .metric-value-small {
        font-size: 0.75rem;
    }
    .result-card {
        background: rgba(17, 17, 17, 0.25);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(213, 255, 64, 0.15);
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .result-card::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 16px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(213,255,64,0.25), rgba(213,255,64,0.05), rgba(213,255,64,0.15));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
        opacity: 0.5;
    }
    .result-card .cluster-label {
        font-size: 2.5rem;
        font-weight: 800;
        color: #D5FF40 !important;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .result-card .keywords {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 0.5rem;
        margin-top: 0.8rem;
    }
    .result-card .keyword-tag {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #D5FF40 !important;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .metric-box {
        background: rgba(17, 17, 17, 0.25);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(213, 255, 64, 0.15);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        position: relative;
        overflow: hidden;
    }
    .metric-box::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 16px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(213,255,64,0.25), rgba(213,255,64,0.05), rgba(213,255,64,0.15));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
        opacity: 0.5;
    }
    .metric-box .value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #D5FF40 !important;
    }
    .metric-box .label {
        font-size: 0.7rem;
        color: #D5FF40 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.2rem;
    }
    .stRadio > div { flex-direction: row !important; gap: 0.5rem; }
    .stRadio label {
        background: #111111 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
        padding: 0.5rem 1.2rem !important;
        color: #D5FF40 !important;
        font-weight: 500 !important;
    }
    .stRadio label:hover { border-color: #D5FF40 !important; }
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea,
    div[data-testid="stSelectbase"] > div {
        background: #111111 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
        color: #D5FF40 !important;
    }
    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #D5FF40 !important;
        box-shadow: 0 0 0 2px rgba(213, 255, 64, 0.3) !important;
    }
    .stButton button {
        background: #D5FF40 !important;
        color: #111111 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.5rem 2rem !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        transition: all 0.2s !important;
        width: 100%;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(213, 255, 64, 0.4) !important;
    }
    div[data-testid="stTabs"] button {
        color: #D5FF40 !important;
        font-weight: 500 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1.2rem !important;
        border-radius: 10px !important;
        border: 1px solid transparent !important;
        transition: all 0.2s !important;
    }
    div[data-testid="stTabs"] button:hover {
        color: #D5FF40 !important;
        background: rgba(213, 255, 64, 0.1) !important;
        border-color: rgba(213, 255, 64, 0.2) !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #111111 !important;
        background: #D5FF40 !important;
        border-color: #D5FF40 !important;
    }
    .stProgress > div > div > div > div { background: #D5FF40 !important; }
    hr { border-color: rgba(255,255,255,0.08) !important; }
    .footer {
        text-align: center;
        color: #D5FF40 !important;
        font-size: 0.8rem;
        padding: 2rem 0 1rem;
    }
    table { color: #D5FF40 !important; }
    thead tr th { background: #111111 !important; color: #D5FF40 !important; border-bottom: 1px solid #D5FF40 !important; }
    tbody tr:nth-child(even) td { background: rgba(17,17,17,0.5) !important; }
    tbody tr:hover td { background: rgba(213, 255, 64, 0.15) !important; }
    .stAlert { background: #111111 !important; border: 1px solid #D5FF40 !important; color: #D5FF40 !important; }
</style>
""", unsafe_allow_html=True)

DISASTER_KEYWORDS = {
    'gempa', 'tsunami', 'banjir', 'erupsi', 'gunung', 'longsor', 'tanah',
    'angin', 'puting', 'beliung', 'kebakaran', 'api', 'karhutla', 'badai',
    'cuaca', 'ekstrem', 'hujan', 'deras', 'korban', 'tewas', 'evakuasi',
    'pengungsian', 'bencana', 'alam', 'darurat'
}

MODEL_COLORS = {
    'HDBSCAN': '#7a9c00',
    'KMeans': '#8fb800',
    'Agglomerative': '#a3cc00',
    'BIRCH': '#b8e600',
}

ALGO_DESCRIPTIONS = {
    'HDBSCAN': ' Density-based clustering — otomatis menentukan jumlah cluster berdasarkan densitas data',
    'KMeans': ' Partition-based — membagi data ke k cluster berdasarkan jarak ke centroid',
    'Agglomerative': ' Hierarchical clustering — menggabungkan data secara bottom-up',
    'BIRCH': ' Hierarchical CF-Tree — efisien untuk dataset besar',
}


@st.cache_resource
def load_evaluation():
    path = os.path.join(MODEL_DIR, 'training_results.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


@st.cache_resource
def load_dataset_metadata():
    path = os.path.join(MODEL_DIR, 'dataset_metadata.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


@st.cache_resource
def load_model(model_name):
    path = os.path.join(MODEL_DIR, model_name)
    with open(os.path.join(path, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    with open(os.path.join(path, 'cluster_model.pkl'), 'rb') as f:
        cluster_model = pickle.load(f)
    with open(os.path.join(path, 'cluster_labels.pkl'), 'rb') as f:
        cluster_labels = pickle.load(f)
    with open(os.path.join(path, 'top_words.pkl'), 'rb') as f:
        top_words = pickle.load(f)
    with open(os.path.join(path, 'cluster_names.pkl'), 'rb') as f:
        cluster_names = pickle.load(f)
    with open(os.path.join(path, 'svd_model.pkl'), 'rb') as f:
        svd_model = pickle.load(f)
    with open(os.path.join(path, 'cluster_word_freq.pkl'), 'rb') as f:
        cluster_word_freq = pickle.load(f)
    feature_names = np.load(os.path.join(path, 'feature_names.npy'), allow_pickle=True)
    svd_coords = np.load(os.path.join(path, 'svd_coords.npy'), allow_pickle=True)
    tfidf_vectors = np.load(os.path.join(path, 'tfidf_vectors.npy'), allow_pickle=True)

    centroid_predictor = None
    centroid_path = os.path.join(path, 'agglomerative_centroid.pkl')
    if os.path.exists(centroid_path):
        with open(centroid_path, 'rb') as f:
            centroid_predictor = pickle.load(f)

    return (vectorizer, cluster_model, centroid_predictor, cluster_labels,
            top_words, cluster_names, feature_names, svd_model, svd_coords,
            tfidf_vectors, cluster_word_freq)


def scrap_news(url):
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()
        text = None
        article = soup.find('article')
        if article:
            text = article.get_text(separator=' ', strip=True)
        if not text or len(text) < 50:
            target = soup.find('div', class_=re.compile(r'theme-post-content'))
            if target:
                text = target.get_text(separator=' ', strip=True)
        if not text or len(text) < 50:
            target = soup.find('div', class_=re.compile(r'entry-content'))
            if target:
                text = target.get_text(separator=' ', strip=True)
        if not text or len(text) < 50:
            target = soup.find('div', class_=re.compile(r'post-content'))
            if target:
                text = target.get_text(separator=' ', strip=True)
        if not text or len(text) < 50:
            target = soup.find('div', itemprop='articleBody')
            if target:
                text = target.get_text(separator=' ', strip=True)
        if not text or len(text) < 50:
            body = soup.find('body')
            if body:
                candidates = body.find_all(['div', 'section', 'main'])
                best = None
                best_count = 0
                for c in candidates:
                    p_count = len(c.find_all('p', recursive=False))
                    if p_count > best_count:
                        best_count = p_count
                        best = c
                if best:
                    text = best.get_text(separator=' ', strip=True)
                else:
                    text = body.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text).strip()
        if not text or len(text) < 50:
            return None, "Gagal mengekstrak konten berita dari URL"
        return text, None
    except Exception as e:
        return None, f"Gagal mengakses URL: {str(e)}"


def get_cluster_display(cluster_names, cluster_id):
    cluster_id = int(cluster_id)
    if cluster_id in cluster_names:
        return cluster_names[cluster_id]
    return f'Cluster {cluster_id}'


def plot_wordcloud_grid(cluster_word_freq, cluster_names, distribusi, max_cols=4, max_clusters=12):
    labels = sorted(cluster_word_freq.keys())
    if len(labels) > max_clusters:
        labels = labels[:max_clusters]
    n = len(labels)
    if n == 0:
        return None
    n_cols = min(max_cols, n)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, lbl in enumerate(labels):
        ax = axes[idx]
        freq = cluster_word_freq.get(lbl, {})
        cname = cluster_names.get(lbl, f'Cluster {lbl}')
        nd = distribusi.get(lbl, 0) if distribusi else 0

        if not freq:
            ax.set_title(f'{cname}\n({nd} docs)', color='#555555', fontsize=11)
            ax.axis('off')
            continue

        wc = WordCloud(width=400, height=300, background_color='#FFFFFF',
                       colormap='Oranges', max_words=50, collocations=False,
                       random_state=42)
        wc.generate_from_frequencies(freq)
        ax.imshow(wc, interpolation='bilinear')
        ax.set_title(f'{cname} ({nd} docs)', color='#111111', fontsize=11, fontweight='bold')
        ax.axis('off')

    for idx in range(n, len(axes)):
        axes[idx].axis('off')

    fig.patch.set_facecolor('#FFFFFF')
    plt.tight_layout()
    return fig


def predict(text):
    stopwords = sastrawi_stopwords

    main_body = re.split(r'\bBaca\s+juga\s*:?\s*', text, maxsplit=1, flags=re.IGNORECASE)[0]
    clean = clean_text(main_body, stopwords, use_stem=False)
    if len(clean.split()) < 2:
        clean = clean_text(text, stopwords, use_stem=False)
        if len(clean.split()) < 2:
            return {'error': "Teks terlalu pendek setelah preprocessing (min 2 kata)"}

    tokens = set(clean.split())
    if not tokens & DISASTER_KEYWORDS:
        return {'label': -2, 'cluster_name': 'Bukan Berita Bencana',
                'desc': 'Teks tidak mengandung kata kunci bencana alam yang dikenali'}

    (vectorizer, cluster_model, _, _,
     top_words, cluster_names, feature_names, svd_model, _,
     tfidf_vectors, cluster_word_freq) = load_model('KMeans')

    X = vectorizer.transform([clean])
    X_norm = normalize(X, norm='l2')

    label = int(cluster_model.predict(X_norm)[0])

    # SVD, similarity, keywords
    X_dense = X_norm.toarray()
    input_svd = svd_model.transform(X_dense)

    sims = cosine_similarity(X_norm, tfidf_vectors)[0]
    top5_idx = np.argsort(sims)[::-1][:5]

    vec = X_norm.toarray()[0]
    top_indices = np.argsort(vec)[::-1][:10]
    input_top_words = [(str(feature_names[i]), float(vec[i]))
                        for i in top_indices if vec[i] > 0]

    input_words_tfidf = {w for w, _ in input_top_words}
    cluster_keywords = set(top_words.get(int(label), []))
    matching_keywords = list(input_words_tfidf & cluster_keywords)

    dataset_meta = load_dataset_metadata()
    similar_docs = []
    for idx in top5_idx:
        doc = dataset_meta[idx]
        similar_docs.append({
            'title': doc.get('title', f'Dokumen #{idx}'),
            'date': str(doc.get('date', '')),
            'link': doc.get('link', ''),
            'score': float(sims[idx]),
        })

    return {
        'label': int(label),
        'cluster_name': cluster_names.get(int(label), f'Cluster {label}'),
        'keywords': top_words.get(int(label), []),
        'input_top_words': input_top_words,
        'similar_docs': similar_docs,
        'svd_coord': (float(input_svd[0, 0]), float(input_svd[0, 1])),
        'matching_keywords': matching_keywords,
    }


def render_dataset_dashboard():
    st.markdown("""
    <div class="hero">
        <div class="hero-glass">
            <div class="badge">📊 ANALISIS & PERBANDINGAN</div>
            <h1>Dashboard Dataset</h1>
            <p>Gambaran umum dataset dan perbandingan 4 algoritma clustering — 1.419 dokumen berita Indonesia</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    eval_results = load_evaluation()
    dataset_meta = load_dataset_metadata()

    total_docs = len(dataset_meta)
    total_algo = len(eval_results)
    total_clusters_all = sum(r['n_clusters'] for r in eval_results if r['n_clusters'] is not None)

    col1, col2, col3, col4 = st.columns(4)
    col1.markdown(f'<div class="metric-box"><div class="value">{total_docs}</div><div class="label">Total Berita</div></div>', unsafe_allow_html=True)
    col2.markdown(f'<div class="metric-box"><div class="value">{total_algo}</div><div class="label">Algoritma</div></div>', unsafe_allow_html=True)
    col3.markdown(f'<div class="metric-box"><div class="value">{total_clusters_all}</div><div class="label">Total Cluster</div></div>', unsafe_allow_html=True)
    col4.markdown(f'<div class="metric-box"><div class="value" style="font-size:1.2rem;">K-Means</div><div class="label">Terbaik</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Dynamic metric comparison chart
    st.markdown("<h3>Perbandingan Metrik Evaluasi</h3>", unsafe_allow_html=True)
    metric_options = {
        'Silhouette Score': 'silhouette',
        'Davies-Bouldin Score': 'davies_bouldin',
        'Calinski-Harabasz Score': 'calinski_harabasz',
        'Jumlah Cluster': 'n_clusters',
        'Waktu (detik)': 'processing_time',
    }
    selected_metric = st.selectbox("Pilih metrik", list(metric_options.keys()))
    metric_key = metric_options[selected_metric]

    fig, ax = plt.subplots(figsize=(10, 3.5))
    names = [r['name'] for r in eval_results]
    values = [r[metric_key] if r[metric_key] is not None else 0 for r in eval_results]
    colors = [MODEL_COLORS.get(n, '#8fb800') for n in names]
    bars = ax.bar(names, values, color=colors, edgecolor='none', width=0.5)
    for bar, v in zip(bars, values):
        label = f'{v:.4f}' if isinstance(v, float) else str(v)
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                label, ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')
    ax.set_ylabel(selected_metric, color='#D5FF40')
    ax.tick_params(colors='#c0c2b8')
    ax.set_facecolor('#FFFFFF')
    fig.patch.set_facecolor('#FFFFFF')
    ax.spines['bottom'].set_color((0, 0, 0, 0.1))
    ax.spines['left'].set_color((0, 0, 0, 0.1))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='x', colors='#555555')
    ax.tick_params(axis='y', colors='#c0c2b8')
    if max(values) > 0:
        ax.set_ylim(0, max(values) * 1.2)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # Comparison cards
    st.markdown("<h3>Perbandingan Algoritma</h3>", unsafe_allow_html=True)
    comp_cols = st.columns(len(eval_results))
    for i, r in enumerate(eval_results):
        name = r['name']
        sil = r['silhouette']
        db = r['davies_bouldin']
        ch = r['calinski_harabasz']
        nc = r['n_clusters']
        wt = r['processing_time']
        with comp_cols[i]:
            st.markdown(f"""
            <div class="algo-card">
                <h3>{name}</h3>
                <hr>
                <div class="metric-row">
                    <span class="metric-label">Silhouette ↑</span>
                    <span class="metric-value">{sil:.4f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Davies-Bouldin ↓</span>
                    <span class="metric-value">{db:.4f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Calinski-Harabasz ↑</span>
                    <span class="metric-value">{ch:.2f}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Cluster</span>
                    <span class="metric-value">{nc}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Waktu</span>
                    <span class="metric-value">{wt:.1f}s</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Preprocessing</span>
                    <span class="metric-value metric-value-small">{r['preprocessing']}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">TF-IDF</span>
                    <span class="metric-value metric-value-small">{r['tfidf']}</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Parameter</span>
                    <span class="metric-value metric-value-small">{r['params']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Cluster distribution bar chart
    st.markdown("<h3>Distribusi Berita per Cluster</h3>", unsafe_allow_html=True)
    dist_algo = st.selectbox("Pilih algoritma", AVAILABLE_MODELS, key="dist_algo")
    dist_data = None
    for r in eval_results:
        if r['name'] == dist_algo:
            dist_data = r.get('distribusi', {})
            break

    if dist_data:
        _, _, _, _, _, cluster_names_dist, _, _, _, _, _ = load_model(dist_algo)
        labels_dist = sorted(dist_data.keys())
        values_dist = [dist_data[k] for k in labels_dist]
        bar_labels = [cluster_names_dist.get(int(k), f'Cluster {k}') for k in labels_dist]

        fig, ax = plt.subplots(figsize=(10, 4))
        colors_bar = plt.cm.Set2(np.linspace(0, 1, len(labels_dist)))
        bars = ax.bar(range(len(labels_dist)), values_dist, color=colors_bar, edgecolor='none', width=0.6)
        ax.set_xticks(range(len(labels_dist)))
        ax.set_xticklabels(bar_labels, rotation=30, ha='right', fontsize=9)
        for bar, v in zip(bars, values_dist):
            offset = max(values_dist) * 0.02
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                    str(int(v)), ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')
        ax.set_ylabel('Jumlah Berita', color='#D5FF40')
        ax.set_facecolor('#FFFFFF')
        fig.patch.set_facecolor('#FFFFFF')
        ax.spines['bottom'].set_color((0, 0, 0, 0.1))
        ax.spines['left'].set_color((0, 0, 0, 0.1))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='x', colors='#555555')
        ax.tick_params(axis='y', colors='#c0c2b8')
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Tidak ada data distribusi untuk algoritma ini.")

    st.markdown("---")

    # Word Cloud with algo selector
    st.markdown("<h3>Word Cloud per Cluster</h3>", unsafe_allow_html=True)
    algo_wc = st.selectbox("Pilih algoritma", AVAILABLE_MODELS, key="algo_wc")
    _, _, _, _, _, cluster_names, _, _, _, _, cluster_word_freq = load_model(algo_wc)
    er_map = {r['name']: r for r in eval_results}
    dist = er_map[algo_wc].get('distribusi', {})

    fig = plot_wordcloud_grid(cluster_word_freq, cluster_names, dist, max_cols=4)
    if fig:
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Tidak ada word cloud untuk algoritma ini.")

    st.markdown("<div class='footer'>© 2026 Clustering Berita Bencana — Dataset: 1.419 dokumen berita bencana Indonesia</div>", unsafe_allow_html=True)


def render_prediction():
    st.markdown("""
    <div class="hero">
        <div class="hero-glass">
            <div class="badge">📰 PREDIKSI BERITA BARU</div>
            <h1>Clustering Berita Baru</h1>
            <p>Masukkan berita untuk mengetahui kategori bencana dan kemiripan dengan dataset</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if 'fetched_content' not in st.session_state:
        st.session_state.fetched_content = ""

    col_inp, col_mod = st.columns([1.2, 1])

    with col_inp:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<h3><span class="icon">📄</span> Input Berita</h3>', unsafe_allow_html=True)

        input_mode = st.radio(
            "Pilih sumber berita",
            [" Teks Berita", " Link URL", " Upload .txt"],
            horizontal=True, label_visibility="collapsed"
        )

        news_text = ""

        if "Teks" in input_mode:
            st.session_state.fetched_content = ""
            news_text = st.text_area("Masukkan teks berita", placeholder="Tempel teks berita di sini...", height=180)

        elif "Upload" in input_mode:
            st.session_state.fetched_content = ""
            uploaded = st.file_uploader("Pilih file .txt", type='txt')
            if uploaded is not None:
                stringio = io.StringIO(uploaded.getvalue().decode('utf-8'))
                news_text = stringio.read()
                st.text_area("Konten file:", value=news_text, height=180, key="uploaded_display")
            else:
                news_text = ""

        else:
            url = st.text_input("Masukkan URL berita", placeholder="https://news.detik.com/...")
            col_u1, col_u2 = st.columns([3, 1])
            with col_u1:
                fetch_btn = st.button(" Ambil Konten", use_container_width=True)
            with col_u2:
                clear_btn = st.button(" Hapus", use_container_width=True)
            if clear_btn:
                st.session_state.fetched_content = ""
            if fetch_btn and url:
                with st.spinner("Mengambil konten berita..."):
                    content, error = scrap_news(url)
                if error:
                    st.error(error)
                else:
                    st.session_state.fetched_content = content
                    st.success("Konten berhasil diambil!")
            if st.session_state.fetched_content:
                news_text = st.text_area("Konten berita:", value=st.session_state.fetched_content, height=180, key="fetched_display")
            elif url and not fetch_btn:
                st.info("Klik tombol 'Ambil Konten' untuk mengambil berita")
            else:
                news_text = ""

        st.markdown('</div>', unsafe_allow_html=True)

    with col_mod:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<h3><span class="icon">🤖</span> K-Means Clustering</h3>', unsafe_allow_html=True)

        st.caption(ALGO_DESCRIPTIONS['KMeans'])

        eval_results = load_evaluation()
        er_map = {r['name']: r for r in eval_results}
        er = er_map['KMeans']

        st.markdown('<div style="display:flex;gap:0.5rem;margin-top:0.8rem;">', unsafe_allow_html=True)
        cols_inner = st.columns(3)
        nc = er['n_clusters']
        cols_inner[0].markdown(f'<div class="metric-box"><div class="value">{nc}</div><div class="label">Cluster</div></div>', unsafe_allow_html=True)
        dist = er.get('distribusi', {})
        maxc = max(dist.values()) if dist else 0
        cols_inner[1].markdown(f'<div class="metric-box"><div class="value">{maxc}</div><div class="label">Max/Cluster</div></div>', unsafe_allow_html=True)
        sil = er['silhouette']
        cols_inner[2].markdown(f'<div class="metric-box"><div class="value">{sil:.3f}</div><div class="label">Silhouette</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        classify_btn = st.button(" Clustering", use_container_width=True, type="primary")

        st.markdown('</div>', unsafe_allow_html=True)

    # --- Results ---
    if classify_btn and news_text.strip():
        with st.spinner("Menganalisis berita dengan K-Means..."):
            result = predict(news_text)

        if 'error' in result:
            st.error(result['error'])
        else:
            st.markdown("---")
            st.markdown('<h3 style="text-align:center;">📊 Hasil Clustering</h3>', unsafe_allow_html=True)

            if result['label'] == -2:
                col_a, col_b, col_c = st.columns([1, 2, 1])
                with col_b:
                    st.markdown("""
                    <div class="result-card" style="background:linear-gradient(135deg,rgba(200,200,200,0.15),rgba(220,220,220,0.08));border-color:rgba(150,150,150,0.3);">
                        <div class="cluster-label" style="color:#888888 !important;font-size:2rem;">Bukan Berita Bencana</div>
                        <div style="color:#888888;font-size:0.9rem;margin-top:0.5rem;">
                            Teks tidak mengandung kata kunci bencana alam yang dikenali
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            else:
                # Normal result
                res = result
                col_desc, col_chart = st.columns([1, 1])

                with col_desc:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="cluster-label">{res['cluster_name']}</div>
                        <div style="color:#555555;font-size:0.9rem;margin-bottom:0.3rem;">
                            Model: K-Means | Cluster #{res['label']}
                        </div>
                        <div class="keywords">
                            {' '.join(f'<span class="keyword-tag">{w}</span>' for w in res['keywords'][:10])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Keywords & TF-IDF
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown("<h4 style='margin-bottom:0.5rem;'>Top Kata TF-IDF Berita Ini</h4>", unsafe_allow_html=True)
                    st.markdown("" + ' '.join(
                        f'<span class="keyword-tag" style="font-size:{0.7+min(s*2, 1.3)}rem;">{w}</span>'
                        for w, s in res['input_top_words'][:10]
                    ), unsafe_allow_html=True)
                    if res['matching_keywords']:
                        st.markdown("<h4 style='margin-top:1rem;margin-bottom:0.5rem;'>✓ Kata Cocok dengan Cluster</h4>", unsafe_allow_html=True)
                        st.markdown("" + ' '.join(
                            f'<span class="keyword-tag" style="background:rgba(213,255,64,0.15);border-color:#D5FF40;">{w}</span>'
                            for w in res['matching_keywords']
                        ), unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_chart:
                    # Scatter plot with red dot
                    _, _, _, cluster_labels, _, cluster_names, _, _, svd_coords, _, _ = load_model('KMeans')
                    fig, ax = plt.subplots(figsize=(7, 5))
                    unique_labels = sorted(set(cluster_labels))
                    for lbl in unique_labels:
                        mask = cluster_labels == lbl
                        cname = cluster_names.get(int(lbl), f'C{lbl}')
                        color = plt.cm.tab20(int(lbl) % 20)
                        ax.scatter(svd_coords[mask, 0], svd_coords[mask, 1],
                                  s=15, c=[color], label=f'{cname}', alpha=0.5, edgecolors='none')
                    svd_pt = res['svd_coord']
                    ax.scatter(svd_pt[0], svd_pt[1], s=200, c='red', marker='*', edgecolors='white',
                              linewidth=1.5, zorder=5, label='Berita Baru')
                    ax.set_title('Posisi Berita Baru (SVD 2D)', color='#111111', fontsize=11)
                    ax.set_facecolor('#FFFFFF')
                    fig.patch.set_facecolor('#FFFFFF')
                    ax.spines['bottom'].set_color((0, 0, 0, 0.1))
                    ax.spines['left'].set_color((0, 0, 0, 0.1))
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.tick_params(colors='#D5FF40')
                    ax.legend(loc='best', fontsize=6, facecolor=(0, 0, 0, 0), labelcolor='#D5FF40',
                             framealpha=0.3, borderaxespad=0.3)
                    st.pyplot(fig)
                    plt.close(fig)

                # Similar docs
                st.markdown("---")
                st.markdown("<h4>📋 Berita Paling Mirip di Dataset</h4>", unsafe_allow_html=True)
                if res['similar_docs']:
                    sim_df = pd.DataFrame(res['similar_docs'])
                    sim_df.columns = ['Judul', 'Tanggal', 'URL', 'Skor Kemiripan']
                    sim_df['Skor Kemiripan'] = sim_df['Skor Kemiripan'].apply(lambda x: f"{x:.4f}")
                    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    elif classify_btn:
        st.warning("Silakan masukkan teks berita terlebih dahulu")

    st.markdown("<div class='footer'>© 2026 Clustering Berita Bencana — Dataset: 1.419 dokumen berita bencana Indonesia</div>", unsafe_allow_html=True)


def main():
    tab1, tab2 = st.tabs(["  📊 Dashboard & Perbandingan", "  📰 Prediksi Berita Baru"])
    with tab1:
        render_dataset_dashboard()
    with tab2:
        render_prediction()


if __name__ == '__main__':
    main()