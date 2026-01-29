#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
document_composer_hybrid.py
===========================
Compositeur de documents e-learning avec prédicteur RST hybride (80% précision)
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import sys

# Import du prédicteur hybride
try:
    from rst_predictor_wrapper import HybridRSTPredictor
except ImportError:
    print("❌ Erreur : rst_predictor_wrapper.py introuvable")
    sys.exit(1)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'SEMANTIC_INDEX': 'data/semantic_index.json',
    'EMBEDDINGS_FILE': 'data/embeddings.npy',
    'BERT_RST_MODEL': 'bert_rst_fused_model',
    'SENTENCE_BERT_MODEL': 'sentence-transformers/all-MiniLM-L6-v2',
    'TOP_K': 10,
    'MIN_SIMILARITY': 0.3,
    'OUTPUT_DIR': 'generated_docs'
}

# ============================================================================
# DOCUMENT COMPOSER
# ============================================================================

class HybridDocumentComposer:
    """Compositeur avec prédicteur RST hybride."""
    
    def __init__(self, 
                 index_file=CONFIG['SEMANTIC_INDEX'],
                 embeddings_file=CONFIG['EMBEDDINGS_FILE'],
                 bert_rst_model=CONFIG['BERT_RST_MODEL'],
                 sentence_bert_model=CONFIG['SENTENCE_BERT_MODEL']):
        """Initialise le compositeur."""
        print("="*70)
        print("INITIALISATION DU COMPOSITEUR HYBRIDE")
        print("="*70)
        
        print("\n1️⃣  Index sémantique...")
        self._load_semantic_index(index_file, embeddings_file)
        
        print("\n2️⃣  Sentence-BERT...")
        self.sentence_model = SentenceTransformer(sentence_bert_model)
        print(f"   ✅ {sentence_bert_model}")
        
        print("\n3️⃣  Prédicteur RST hybride...")
        self.rst_predictor = HybridRSTPredictor(bert_rst_model)
        print("   ✅ 80% précision")
        
        print("\n" + "="*70)
        print("✅ COMPOSITEUR PRÊT !")
        print("="*70)
    
    def _load_semantic_index(self, index_file, embeddings_file):
        """Charge index et embeddings."""
        if not Path(index_file).exists():
            raise FileNotFoundError(f"Index introuvable : {index_file}")
        
        with open(index_file, 'r', encoding='utf-8') as f:
            self.index = json.load(f)
        
        self.embeddings = np.load(embeddings_file)
        print(f"   ✅ {len(self.index)} segments")
    
    def search_segments(self, query: str, top_k=10, 
                       domain=None, min_similarity=0.3):
        """Recherche segments pertinents."""
        query_embedding = self.sentence_model.encode([query])[0]
        
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        if domain:
            valid_indices = [
                i for i, seg in enumerate(self.index)
                if seg['metadata'].get('domain') == domain
            ]
            filtered = [(i, similarities[i]) for i in valid_indices]
        else:
            filtered = list(enumerate(similarities))
        
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, sim in filtered[:top_k]:
            if sim >= min_similarity:
                segment = self.index[idx].copy()
                segment['similarity'] = float(sim)
                results.append(segment)
        
        return results
    
    def compose_document(self, query: str, max_segments=5,
                        domain=None, strategy='smart'):
        """Compose un document."""
        print("\n" + "="*70)
        print(f"COMPOSITION : '{query}'")
        print("="*70)
        
        print(f"\n🔍 Recherche segments (top {max_segments * 2})...")
        candidates = self.search_segments(
            query, 
            top_k=max_segments * 2,
            domain=domain
        )
        
        if not candidates:
            return {
                'query': query,
                'segments': [],
                'rst_relations': [],
                'coherence_score': 0.0,
                'error': 'Aucun segment trouvé'
            }
        
        print(f"   ✅ {len(candidates)} candidats")
        
        if strategy == 'smart':
            print(f"\n🧠 Sélection intelligente avec RST...")
            selected = self._select_smart(candidates, max_segments)
        else:
            selected = candidates[:max_segments]
        
        print(f"   ✅ {len(selected)} segments")
        
        print(f"\n🔗 Relations RST...")
        rst_relations = self.rst_predictor.predict_document_structure(selected)
        print(f"   ✅ {len(rst_relations)} relations")
        
        coherence = self.rst_predictor.get_coherence_score(selected)
        print(f"\n📊 Cohérence (RCS) : {coherence:.3f}")
        
        document = {
            'query': query,
            'domain': domain,
            'generated_at': datetime.now().isoformat(),
            'strategy': strategy,
            'segments': selected,
            'rst_relations': rst_relations,
            'coherence_score': coherence,
            'metadata': {
                'num_segments': len(selected),
                'avg_similarity': np.mean([s['similarity'] for s in selected]),
                'markers_used': sum(1 for r in rst_relations if r['discourse_marker']),
                'edus_used': sum(1 for r in rst_relations if not r['discourse_marker'])
            }
        }
        
        print("\n✅ Document composé !")
        return document
    
    def _select_smart(self, candidates, max_segments):
        """Sélection intelligente avec RST."""
        if len(candidates) <= max_segments:
            return candidates
        
        selected = [candidates[0]]
        
        for _ in range(max_segments - 1):
            best = None
            best_score = -1
            
            for cand in candidates:
                if cand in selected:
                    continue
                
                sim_score = cand['similarity']
                
                rst = self.rst_predictor.predict_relation(
                    selected[-1], cand, strategie='hybride'
                )
                coh_score = rst['confidence']
                
                combined = 0.7 * sim_score + 0.3 * coh_score
                
                if combined > best_score:
                    best_score = combined
                    best = cand
            
            if best:
                selected.append(best)
        
        return selected
    
    def generate_html(self, document, output_file=None):
        """Génère HTML avec annotations RST."""
        print("\n📄 Génération HTML...")
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{document['query']}</title>
    <style>
        body {{
            font-family: 'Segoe UI', sans-serif;
            max-width: 900px;
            margin: 40px auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .query {{
            font-size: 28px;
            font-weight: bold;
        }}
        .metadata {{
            font-size: 14px;
            opacity: 0.9;
            margin-top: 10px;
        }}
        .coherence {{
            background: rgba(255,255,255,0.2);
            padding: 10px 20px;
            border-radius: 5px;
            display: inline-block;
            margin-top: 10px;
        }}
        .segment {{
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .segment-header {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #f0f0f0;
        }}
        .segment-number {{
            background: #667eea;
            color: white;
            padding: 5px 15px;
            border-radius: 20px;
            font-weight: bold;
        }}
        .similarity {{
            background: #e8f5e9;
            color: #2e7d32;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
        }}
        .segment-content {{
            font-size: 16px;
            line-height: 1.8;
            color: #333;
        }}
        .rst-relation {{
            background: #fff3e0;
            border-left: 4px solid #ff9800;
            padding: 15px;
            margin: 15px 0;
            border-radius: 5px;
        }}
        .rst-type {{
            font-weight: bold;
            color: #e65100;
        }}
        .rst-marker {{
            background: #fce4ec;
            color: #c2185b;
            padding: 2px 8px;
            border-radius: 3px;
            font-size: 12px;
            margin-left: 10px;
        }}
        .segment-meta {{
            font-size: 12px;
            color: #999;
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid #f0f0f0;
        }}
    </style>
</head>
<body>
    <div class="header">
        <div class="query">{document['query']}</div>
        <div class="metadata">
            {document['generated_at']} | Strategy: {document['strategy']}
        </div>
        <div class="coherence">
            🎯 RCS: {document['coherence_score']:.3f}
        </div>
    </div>
"""
        
        for i, seg in enumerate(document['segments']):
            html += f"""
    <div class="segment">
        <div class="segment-header">
            <span class="segment-number">Segment {i+1}</span>
            <span class="similarity">Sim: {seg['similarity']:.3f}</span>
        </div>
        <div class="segment-content">{seg['text']}</div>
        <div class="segment-meta">
            📚 {seg['metadata']['doc_title']} | 
            🏷️ {seg['metadata']['domain']} | 
            📏 {seg['metadata']['length']} words
        </div>
    </div>
"""
            
            if i < len(document['rst_relations']):
                rel = document['rst_relations'][i]
                marker = f'<span class="rst-marker">Marker: {rel["discourse_marker"]}</span>' if rel['discourse_marker'] else ''
                
                html += f"""
    <div class="rst-relation">
        <span class="rst-type">➜ {rel['relation']}</span>
        <span style="color:#666;font-size:12px;margin-left:10px;">(conf: {rel['confidence']:.3f})</span>
        {marker}
    </div>
"""
        
        html += """
</body>
</html>
"""
        
        if output_file:
            Path(CONFIG['OUTPUT_DIR']).mkdir(exist_ok=True)
            filepath = Path(CONFIG['OUTPUT_DIR']) / output_file
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html)
            print(f"   ✅ HTML : {filepath}")
        
        return html
    
    def save_document(self, document, filename):
        """Sauvegarde JSON."""
        Path(CONFIG['OUTPUT_DIR']).mkdir(exist_ok=True)
        filepath = Path(CONFIG['OUTPUT_DIR']) / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(document, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ JSON : {filepath}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Demo."""
    print("\n" + "="*70)
    print("DEMO - COMPOSITEUR HYBRIDE")
    print("="*70)
    
    try:
        composer = HybridDocumentComposer()
    except Exception as e:
        print(f"\n❌ Erreur : {e}")
        return
    
    queries = [
    "explain bubble sort step by step",
    "what are data structures",
    "how does quicksort work",
    "explain binary search algorithm"
]
    
    for query in queries:
        doc = composer.compose_document(query, max_segments=5, strategy='smart')
        
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        html_file = f"{query.replace(' ', '_')}_{ts}.html"
        composer.generate_html(doc, html_file)
        
        json_file = html_file.replace('.html', '.json')
        composer.save_document(doc, json_file)
        
        print(f"\n✅ Généré : {html_file}")

if __name__ == "__main__":
    main()