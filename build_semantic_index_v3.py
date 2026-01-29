"""
build_semantic_index_v3.py
===========================
Enhanced version:
- Checks corpus existence and structure
- Handles missing fields
- Creates output folders automatically
- Displays detailed error and progress info
"""

import os
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'CORPUS_FILE': 'data/wikipedia_rst_corpus.json',
    'INDEX_FILE': 'data/semantic_index.json',
    'EMBEDDINGS_FILE': 'data/embeddings.npy',
    'MODEL_NAME': 'sentence-transformers/all-MiniLM-L6-v2',
    'BATCH_SIZE': 32,
}

# ============================================================================
# UTILITAIRES
# ============================================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

def error(msg):
    print(f"❌ ERROR: {msg}")
    sys.exit(1)

def warn(msg):
    print(f"⚠️  WARNING: {msg}")

def ok(msg):
    print(f"✅ {msg}")

# ============================================================================
# CHARGEMENT DU CORPUS
# ============================================================================

def load_corpus(file_path: str):
    """Charge et valide le corpus JSON"""
    print_section("CHARGEMENT DU CORPUS")
    path = Path(file_path)
    if not path.exists():
        error(f"Corpus introuvable: {path.absolute()}")

    with open(path, 'r', encoding='utf-8') as f:
        corpus = json.load(f)

    if not isinstance(corpus, list) or len(corpus) == 0:
        error("Le corpus est vide ou mal formaté (liste de documents attendue).")

    all_segments = []
    skipped_docs = 0

    for doc in corpus:
        if 'segments' not in doc:
            warn(f"Document sans 'segments': {doc.get('filename', 'inconnu')}")
            skipped_docs += 1
            continue

        title = doc.get('metadata', {}).get('title', doc.get('filename', 'unknown'))
        domain = doc.get('metadata', {}).get('domain', 'general')
        level = doc.get('metadata', {}).get('level', 'unspecified')

        for seg in doc['segments']:
            if not seg.get('text'):
                continue
            all_segments.append({
                'id': seg.get('id', ''),
                'text': seg['text'],
                'doc_id': doc.get('doc_id', ''),
                'doc_title': title,
                'domain': domain,
                'level': level,
                'position': seg.get('position', 0),
                'length': seg.get('length', len(seg['text'])),
                'type': seg.get('type', 'paragraph')
            })

    ok(f"{len(corpus)} documents chargés ({skipped_docs} ignorés)")
    ok(f"{len(all_segments)} segments extraits")

    if len(all_segments) == 0:
        error("Aucun segment valide trouvé dans le corpus.")

    return all_segments

# ============================================================================
# CRÉATION DES EMBEDDINGS
# ============================================================================

def create_embeddings(segments, model_name, batch_size):
    """Crée les embeddings de tous les segments"""
    print_section("CRÉATION DES EMBEDDINGS")
    print(f"🔧 Modèle: {model_name}")

    model = SentenceTransformer(model_name)
    ok("Modèle chargé")

    texts = [s['text'] for s in segments]
    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Encodage des segments"):
        batch = texts[i:i + batch_size]
        try:
            emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
            embeddings.extend(emb)
        except Exception as e:
            warn(f"Erreur encodage batch {i}: {e}")

    embeddings = np.array(embeddings)
    ok(f"{len(embeddings)} embeddings créés (dim={embeddings.shape[1]})")
    return embeddings

# ============================================================================
# CONSTRUCTION INDEX
# ============================================================================

def build_index(segments, embeddings):
    """Associe chaque segment à son embedding"""
    print_section("CONSTRUCTION DE L'INDEX SÉMANTIQUE")

    if len(segments) != len(embeddings):
        warn("⚠️ Taille différente entre segments et embeddings — les plus courts seront utilisés.")
        min_len = min(len(segments), len(embeddings))
        segments, embeddings = segments[:min_len], embeddings[:min_len]

    index = []
    for i, (seg, emb) in enumerate(zip(segments, embeddings)):
        index.append({
            'id': seg['id'] or f"seg_{i}",
            'text': seg['text'],
            'embedding_id': i,
            'metadata': {
                'doc_id': seg['doc_id'],
                'doc_title': seg['doc_title'],
                'domain': seg['domain'],
                'level': seg['level'],
                'position': seg['position'],
                'length': seg['length'],
                'type': seg['type']
            }
        })

    ok(f"Index créé avec {len(index)} entrées.")
    return index, embeddings

# ============================================================================
# SAUVEGARDE
# ============================================================================

def save_index(index, embeddings, index_file, embeddings_file):
    """Sauvegarde les fichiers"""
    print_section("SAUVEGARDE DES FICHIERS")
    Path(index_file).parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarde JSON
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    ok(f"Index sauvegardé: {index_file}")

    # Sauvegarde NumPy
    np.save(embeddings_file, embeddings)
    ok(f"Embeddings sauvegardés: {embeddings_file}")
    print(f"💾 Taille du fichier: {embeddings.nbytes / 1024 / 1024:.2f} MB")

# ============================================================================
# TEST RAPIDE
# ============================================================================

def test_search(index, embeddings, model_name):
    """Teste la recherche sémantique sur 3 requêtes simples"""
    print_section("TEST DE RECHERCHE SÉMANTIQUE")
    model = SentenceTransformer(model_name)
    test_queries = [
        "how do sorting algorithms work",
        "introduction to programming",
        "machine learning basics"
    ]

    for query in test_queries:
        print(f"\n🔍 Query: '{query}'")
        q_emb = model.encode([query])[0]
        sims = np.dot(embeddings, q_emb) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q_emb)
        )
        top_idx = np.argsort(sims)[-3:][::-1]
        for i, idx in enumerate(top_idx, 1):
            seg = index[idx]
            print(f"  {i}. ({sims[idx]:.3f}) {seg['text'][:70]}...")
            print(f"     → {seg['metadata']['domain']} [{seg['metadata']['level']}]")

# ============================================================================
# MAIN
# ============================================================================

def main():
    print_section("CONSTRUCTION INDEX SÉMANTIQUE V3")
    if not Path(CONFIG['CORPUS_FILE']).exists():
        error(f"Corpus introuvable : {CONFIG['CORPUS_FILE']}")

    segments = load_corpus(CONFIG['CORPUS_FILE'])
    embeddings = create_embeddings(segments, CONFIG['MODEL_NAME'], CONFIG['BATCH_SIZE'])
    index, embeddings = build_index(segments, embeddings)
    save_index(index, embeddings, CONFIG['INDEX_FILE'], CONFIG['EMBEDDINGS_FILE'])
    test_search(index, embeddings, CONFIG['MODEL_NAME'])

    print_section("✅ INDEX CRÉÉ AVEC SUCCÈS")

# ============================================================================
if __name__ == "__main__":
    main()
