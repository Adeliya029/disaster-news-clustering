import re
import string
import os
import pickle
import numpy as np
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

_URL_RE = re.compile(r'http\S+|www\S+')
_EMAIL_RE = re.compile(r'\S+@\S+')
_NUM_RE = re.compile(r'\d+')
_PUNCT_TABLE = str.maketrans('', '', string.punctuation)
_NON_ALPHA_RE = re.compile(r'[^a-zA-ZÀ-ÿ\s]')
_WS_RE = re.compile(r'\s+')
_NOISE_PHRASES = [
    'scroll to continue with content', 'lihat juga video', 'baca selengkapnya'
]

normalization_dict = {
    'mengguncang': 'guncang', 'diguncang': 'guncang', 'guncangan': 'guncang', 'berguncang': 'guncang',
    'magnitudo': 'gempa', 'mag': 'gempa',
    'kebanjiran': 'banjir', 'membanjiri': 'banjir', 'terendam': 'banjir', 'rendam': 'banjir',
    'genangan': 'banjir', 'menggenangi': 'banjir',
    'longsoran': 'longsor', 'tertimpa': 'longsor', 'tertimbun': 'longsor', 'timbunan': 'longsor',
    'meletus': 'erupsi', 'letusan': 'erupsi', 'vulkanik': 'erupsi', 'abu': 'erupsi', 'lava': 'erupsi',
    'dievakuasi': 'evakuasi', 'mengevakuasi': 'evakuasi', 'evakuasinya': 'evakuasi',
    'pengungsian': 'ungsi', 'mengungsi': 'ungsi', 'diungsikan': 'ungsi',
    'kerusakan': 'rusak', 'merusak': 'rusak', 'rusaknya': 'rusak'
}


def get_stopwords():
    factory = StopWordRemoverFactory()
    sastrawi_stopwords = set(factory.get_stop_words())
    manual_stopwords = {
        'kata', 'ujar', 'ucap', 'ungkap', 'sebut', 'disebut', 'lapor', 'laporan',
        'info', 'informasi', 'data', 'resmi', 'berdasarkan', 'tercatat', 'diketahui',
        'dilansir', 'menurut', 'jelas', 'wib', 'wit', 'wita', 'pukul', 'hari', 'tanggal',
        'tahun', 'senin', 'selasa', 'rabu', 'kamis', 'jumat', 'sabtu', 'minggu',
        'januari', 'februari', 'maret', 'april', 'mei', 'juni', 'juli', 'agustus',
        'september', 'oktober', 'november', 'desember', 'km', 'meter', 'kilometer',
        'derajat', 'lintang', 'bujur', 'utara', 'selatan', 'barat', 'timur', 'lu', 'ls', 'bt',
        'detik', 'detiknews', 'detikcom', 'news', 'content', 'scroll', 'continue', 'with',
        'lihat', 'video', 'simak', 'baca', 'selengkapnya', 'halaman', 'berikut', 'artikel'
    }
    all_stopwords = sastrawi_stopwords.union(manual_stopwords)
    return sastrawi_stopwords, all_stopwords


def build_stem_cache(texts, cache_path='stem_cache.pkl'):
    stem_factory = StemmerFactory()
    stemmer = stem_factory.create_stemmer()
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            stem_cache = pickle.load(f)
        return stem_cache
    all_words = set()
    for doc in texts:
        tokens = re.findall(r'\b[a-zA-ZÀ-ÿ]+\b', doc.lower())
        all_words.update(tokens)
    stem_cache = {}
    for i, word in enumerate(sorted(all_words)):
        stem_cache[word] = stemmer.stem(word)
    with open(cache_path, 'wb') as f:
        pickle.dump(stem_cache, f)
    return stem_cache


def clean_text(text, stopwords_set, use_stem=False, stem_cache=None):
    text = str(text).lower()
    for phrase in _NOISE_PHRASES:
        text = text.replace(phrase, ' ')
    text = _URL_RE.sub(' ', text)
    text = _EMAIL_RE.sub(' ', text)
    text = _NUM_RE.sub(' ', text)
    text = text.translate(_PUNCT_TABLE)
    text = _NON_ALPHA_RE.sub(' ', text)
    text = _WS_RE.sub(' ', text).strip()
    tokens = text.split()
    tokens = [w for w in tokens if w not in stopwords_set and len(w) > 2]
    tokens = [normalization_dict.get(w, w) for w in tokens]
    if use_stem and stem_cache is not None:
        tokens = [stem_cache.get(w, w) for w in tokens]
    return ' '.join(tokens)


def get_preprocessing_config(name):
    sastrawi_stopwords, all_stopwords = get_stopwords()
    configs = {
        'Sastrawi only': {'stopwords': sastrawi_stopwords, 'stem': False},
        'Sastrawi + manual': {'stopwords': all_stopwords, 'stem': False},
        'Sastrawi + manual + stem': {'stopwords': all_stopwords, 'stem': True},
    }
    return configs[name]


def load_data(json_path='berita_bencana_2025_2026_20260610_221143.json'):
    import json
    import pandas as pd
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df['text'] = df['title'].fillna('') + ' ' + df['content'].fillna('')
    df = df.dropna(subset=['text'])
    df = df.drop_duplicates(subset=['title']).reset_index(drop=True)
    return df
