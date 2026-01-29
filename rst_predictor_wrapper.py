#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rst_predictor_wrapper.py
========================
Wrapper pour intégrer le prédicteur RST hybride (80% précision)
dans le système de génération de documents e-learning.
"""

from predicteur_ameliore_marqueurs import PredicteurRSTAmeliore
from multi_level_segmenter import MultiLevelSegmenter
from typing import List, Dict, Tuple

class HybridRSTPredictor:
    """
    Wrapper qui combine :
    - MultiLevelSegmenter (ton système)
    - PredicteurRSTAmeliore (solution hybride 80%)
    """
    
    def __init__(self, model_path='bert_rst_fused_model'):
        """
        Initialise le prédicteur hybride.
        
        Args:
            model_path: Chemin vers le modèle BERT-RST
        """
        print("🔧 Initialisation du prédicteur RST hybride...")
        
        # Charger le prédicteur hybride (80% précision)
        self.predicteur = PredicteurRSTAmeliore(model_path)
        
        # Segmenteur pour EDUs (nécessaire pour EDUs de frontière)
        self.segmenteur = self.predicteur.segmenteur
        
        print("   ✅ Prédicteur hybride chargé")
    
    def predict_relation(self, segment1: Dict, segment2: Dict, 
                        strategie='hybride') -> Dict:
        """
        Prédit la relation RST entre deux segments.
        
        Args:
            segment1: Dict avec 'text', 'id', etc.
            segment2: Dict avec 'text', 'id', etc.
            strategie: 'hybride', 'marqueurs', 'edus', 'premiers_mots'
            
        Returns:
            Dict avec relation, confiance, marqueur, etc.
        """
        text1 = segment1['text'] if isinstance(segment1, dict) else segment1
        text2 = segment2['text'] if isinstance(segment2, dict) else segment2
        
        # Utiliser le prédicteur hybride
        prediction = self.predicteur.predire_relation(
            text1, text2, strategie=strategie
        )
        
        # Formater pour compatibilité avec ton système
        return {
            'relation': prediction['final']['relation'],
            'confidence': prediction['final']['confiance'],
            'strategy': prediction['final']['strategie'],
            'discourse_marker': prediction['marqueurs']['relation'],
            'edu_boundary': {
                'edu1_end': prediction['edus_frontiere']['edu1'],
                'edu2_start': prediction['edus_frontiere']['edu2'],
                'edu_relation': prediction['edus_frontiere']['relation']
            },
            'details': prediction  # Détails complets
        }
    
    def predict_document_structure(self, segments: List[Dict], 
                                   max_segments=None) -> List[Dict]:
        """
        Prédit les relations RST pour tous les segments d'un document.
        
        Args:
            segments: Liste de segments avec 'text', 'id', etc.
            max_segments: Limite le nombre de segments (optionnel)
            
        Returns:
            Liste de relations entre segments consécutifs
        """
        if max_segments:
            segments = segments[:max_segments]
        
        relations = []
        
        for i in range(len(segments) - 1):
            relation = self.predict_relation(segments[i], segments[i+1])
            
            relations.append({
                'from_segment': segments[i].get('id', i),
                'to_segment': segments[i+1].get('id', i+1),
                'position': i,
                **relation
            })
        
        return relations
    
    def get_coherence_score(self, segments: List[Dict]) -> float:
        """
        Calcule un score de cohérence rhétorique pour le document.
        
        Args:
            segments: Liste de segments du document
            
        Returns:
            Score entre 0 et 1 (moyenne des confidences)
        """
        relations = self.predict_document_structure(segments)
        
        if not relations:
            return 0.0
        
        # Score basé sur la confiance des prédictions
        confidences = [r['confidence'] for r in relations]
        return sum(confidences) / len(confidences)
    
    def filter_by_relation(self, segments: List[Dict], 
                          target_relation: str) -> List[Tuple[int, int]]:
        """
        Trouve les paires de segments qui ont une relation spécifique.
        
        Args:
            segments: Liste de segments
            target_relation: Relation RST recherchée (ex: 'elaboration-additional')
            
        Returns:
            Liste de (index1, index2) des paires correspondantes
        """
        relations = self.predict_document_structure(segments)
        
        pairs = []
        for rel in relations:
            if rel['relation'] == target_relation:
                pairs.append((rel['position'], rel['position'] + 1))
        
        return pairs


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def analyze_wikipedia_corpus(corpus_file: str, 
                             model_path='bert_rst_fused_model',
                             max_docs=10):
    """
    Analyse un corpus Wikipedia avec le prédicteur hybride.
    
    Args:
        corpus_file: Fichier JSON du corpus
        model_path: Chemin vers BERT-RST
        max_docs: Nombre max de documents à analyser
        
    Returns:
        Statistiques d'analyse
    """
    import json
    
    print("="*70)
    print("ANALYSE CORPUS WIKIPEDIA AVEC PRÉDICTEUR HYBRIDE")
    print("="*70)
    
    # Charger corpus
    print(f"\n📂 Chargement : {corpus_file}")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        corpus = json.load(f)
    
    if max_docs:
        corpus = corpus[:max_docs]
    
    print(f"✅ {len(corpus)} documents chargés")
    
    # Initialiser prédicteur
    predictor = HybridRSTPredictor(model_path)
    
    # Analyser chaque document
    all_relations = []
    
    for i, doc in enumerate(corpus, 1):
        print(f"\n📄 Document {i}/{len(corpus)}: {doc.get('metadata', {}).get('title', 'Unknown')}")
        
        segments = doc.get('segments', [])
        if not segments:
            print("   ⚠️ Pas de segments")
            continue
        
        # Prédire relations
        relations = predictor.predict_document_structure(segments)
        all_relations.extend(relations)
        
        # Score de cohérence
        score = predictor.get_coherence_score(segments)
        print(f"   Cohérence : {score:.3f}")
        print(f"   Relations : {len(relations)}")
    
    # Statistiques globales
    print("\n" + "="*70)
    print("📊 STATISTIQUES GLOBALES")
    print("="*70)
    
    relation_counts = {}
    marker_count = 0
    conf_total = 0
    
    for rel in all_relations:
        relation_counts[rel['relation']] = relation_counts.get(rel['relation'], 0) + 1
        conf_total += rel['confidence']
        if rel['discourse_marker']:
            marker_count += 1
    
    print(f"\nTotal relations : {len(all_relations)}")
    print(f"Confiance moyenne : {conf_total/len(all_relations):.3f}")
    print(f"Marqueurs détectés : {marker_count} ({marker_count/len(all_relations)*100:.1f}%)")
    
    print("\nDistribution :")
    for rel, count in sorted(relation_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {rel:30s} : {count:4d} ({count/len(all_relations)*100:5.1f}%)")
    
    return {
        'total_relations': len(all_relations),
        'avg_confidence': conf_total/len(all_relations),
        'marker_percentage': marker_count/len(all_relations)*100,
        'distribution': relation_counts
    }


# ============================================================================
# DEMO
# ============================================================================

def demo():
    """Démonstration rapide"""
    print("="*70)
    print("DEMO - PRÉDICTEUR RST HYBRIDE")
    print("="*70)
    
    # Initialiser
    predictor = HybridRSTPredictor('bert_rst_fused_model')
    
    # Deux paragraphes de test
    segments = [
        {
            'id': 'seg_1',
            'text': "Machine learning is a branch of artificial intelligence that enables computer systems to learn from data. Unlike traditional programming, ML algorithms discover patterns automatically."
        },
        {
            'id': 'seg_2',
            'text': "However, these models require massive amounts of training data to achieve good performance. The quality of training data directly determines the model's effectiveness."
        }
    ]
    
    # Prédire
    print("\n🔬 Prédiction...")
    relation = predictor.predict_relation(segments[0], segments[1])
    
    print(f"\nRésultat :")
    print(f"  Relation : {relation['relation']}")
    print(f"  Confiance : {relation['confidence']:.3f}")
    print(f"  Stratégie : {relation['strategy']}")
    print(f"  Marqueur : {relation['discourse_marker'] or 'Aucun'}")
    
    # Score de cohérence
    print(f"\n📊 Score de cohérence du document : {predictor.get_coherence_score(segments):.3f}")
    
    print("\n✅ Demo terminée !")


if __name__ == "__main__":
    demo()