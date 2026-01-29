"""
prepare_wikipedia_with_rst.py
==============================
Pipeline COMPLET pour préparer corpus Wikipedia avec relations RST

Étapes :
  1. Télécharge articles Wikipedia
  2. Segmente intelligemment (paragraphes pédagogiques)
  3. ⭐ PRÉDIT RELATIONS RST avec votre modèle BERT fine-tuné
  4. Construit structure rhétorique
  5. Sauvegarde corpus prêt pour composition

Usage:
    python prepare_wikipedia_with_rst.py
"""

import json
import wikipediaapi
import re
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import sys

# Importer vos modules
try:
    from multi_level_segmenter import MultiLevelSegmenter
    from rst_relation_predictor import RSTPredictor
except ImportError:
    print("❌ Modules manquants !")
    print("\n💡 Assurez-vous que ces fichiers sont dans le même dossier :")
    print("   - multi_level_segmenter.py")
    print("   - rst_relation_predictor.py")
    sys.exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'RST_MODEL_PATH': 'bert_rst_fused_model',
    'OUTPUT_DIR': Path('data'),
    'OUTPUT_FILE': 'wikipedia_rst_corpus.json',
    
    # Paramètres segmentation
    'SEGMENTATION_MODE': 'pedagogical',  # Paragraphes pour e-learning
    'MIN_WORDS_PARA': 50,
    'MAX_WORDS_PARA': 300,
    
    # Seuil de confiance RST
    'MIN_RST_CONFIDENCE': 0.3,  # Ignorer relations peu sûres
}

# Articles à télécharger (organisés par domaine)
WIKIPEDIA_TOPICS = {
    'computer_science': {
        'beginner': [
            ('Algorithm', 20),
            ('Data_structure', 20),
            ('Bubble_sort', 15),
            ('Array_(data_structure)', 15),
            ('Linked_list', 15),
            ('Stack_(abstract_data_type)', 15),
            ('Queue_(abstract_data_type)', 15),
        ],
        'intermediate': [
            ('Sorting_algorithm', 25),
            ('Quicksort', 20),
            ('Merge_sort', 20),
            ('Binary_search', 15),
            ('Hash_table', 20),
            ('Binary_tree', 20),
            ('Graph_(abstract_data_type)', 20),
            ('Recursion_(computer_science)', 15),
            ('Dynamic_programming', 20),
        ],
        'advanced': [
            ('Computational_complexity', 25),
            ('Big_O_notation', 20),
            ('NP-completeness', 20),
            ('Greedy_algorithm', 15),
        ]
    },
    'mathematics': {
        'beginner': [
            ('Arithmetic', 15),
            ('Algebra', 20),
        ],
        'intermediate': [
            ('Calculus', 25),
            ('Linear_algebra', 25),
            ('Probability', 20),
        ],
        'advanced': [
            ('Abstract_algebra', 20),
            ('Real_analysis', 20),
        ]
    },
    'physics': {
        'intermediate': [
            ('Classical_mechanics', 25),
            ('Electromagnetism', 20),
            ('Thermodynamics', 20),
        ]
    }
}


# ============================================================================
# CLASSE PRINCIPALE
# ============================================================================

class WikipediaRSTCorpusBuilder:
    """
    Construit un corpus Wikipedia avec relations RST prédites
    """
    
    def __init__(self, rst_model_path: str):
        """
        Args:
            rst_model_path: Chemin du modèle BERT-RST entraîné
        """
        print("=" * 70)
        print(" WIKIPEDIA RST CORPUS BUILDER")
        print("=" * 70)
        
        # API Wikipedia
        self.wiki = wikipediaapi.Wikipedia(
            language='en',
            extract_format=wikipediaapi.ExtractFormat.WIKI,
            user_agent='ELearningRSTBuilder/1.0'
        )
        
        # Segmenteur
        print("\n🔧 Initialisation segmenteur...")
        self.segmenter = MultiLevelSegmenter(
            mode=CONFIG['SEGMENTATION_MODE'],
            min_words_para=CONFIG['MIN_WORDS_PARA'],
            max_words_para=CONFIG['MAX_WORDS_PARA']
        )
        
        # Prédicteur RST (VOTRE MODÈLE ENTRAÎNÉ !)
        print("\n📦 Chargement modèle BERT-RST...")
        try:
            self.rst_predictor = RSTPredictor(rst_model_path)
        except FileNotFoundError:
            print(f"\n❌ ERREUR : Modèle RST introuvable : {rst_model_path}")
            print("\n💡 Assurez-vous d'avoir entraîné le modèle :")
            print("   python fine_tune_bert_fused.py")
            sys.exit(1)
        
        self.corpus = []
        self.stats = {
            'total_articles': 0,
            'total_segments': 0,
            'total_relations': 0,
            'failed_articles': 0
        }
    
    def download_and_process_article(
        self,
        page_title: str,
        domain: str,
        level: str,
        max_segments: int = 20
    ) -> Dict:
        """
        Télécharge un article et le traite avec RST
        
        Args:
            page_title: Titre de la page Wikipedia
            domain: Domaine (computer_science, mathematics, etc.)
            level: Niveau (beginner, intermediate, advanced)
            max_segments: Nombre max de segments à extraire
            
        Returns:
            Document traité avec relations RST ou None si échec
        """
        # Télécharger article
        page = self.wiki.page(page_title)
        
        if not page.exists():
            print(f"   ❌ Page introuvable : {page_title}")
            self.stats['failed_articles'] += 1
            return None
        
        # Extraire et nettoyer texte
        text = self._clean_wikipedia_text(page.text)
        
        if len(text.split()) < 200:
            print(f"   ⚠️  Article trop court : {page_title}")
            self.stats['failed_articles'] += 1
            return None
        
        # Tronquer si trop long (garder les max_segments*200 premiers mots)
        words = text.split()
        if len(words) > max_segments * 200:
            text = ' '.join(words[:max_segments * 200])
        
        # Segmenter en paragraphes pédagogiques
        segments = self.segmenter.segment_document(text)
        
        if len(segments) == 0:
            print(f"   ⚠️  Aucun segment extrait : {page_title}")
            self.stats['failed_articles'] += 1
            return None
        
        # Limiter nombre de segments
        segments = segments[:max_segments]
        
        # ⭐ PRÉDIRE RELATIONS RST ENTRE SEGMENTS
        rst_relations = []
        
        if len(segments) > 1:
            for i in range(len(segments) - 1):
                seg1_text = segments[i]['text']
                seg2_text = segments[i + 1]['text']
                
                # Appeler votre modèle BERT-RST fine-tuné !
                relation, confidence = self.rst_predictor.predict(
                    seg1_text,
                    seg2_text
                )
                
                # Filtrer relations peu confiantes
                if confidence >= CONFIG['MIN_RST_CONFIDENCE']:
                    rst_relations.append({
                        'source_idx': i,
                        'target_idx': i + 1,
                        'relation': relation,
                        'confidence': float(confidence),
                        'nucleus': self._infer_nucleus(relation)
                    })
        
        # Enrichir segments avec IDs
        doc_id = f"wiki_{domain}_{page_title.replace(' ', '_').lower()}"
        
        for i, seg in enumerate(segments):
            seg['id'] = f"{doc_id}_seg_{i}"
            seg['doc_id'] = doc_id
        
        # Construire document structuré
        document = {
            'doc_id': doc_id,
            'metadata': {
                'title': page.title,
                'source': 'Wikipedia',
                'url': page.fullurl,
                'domain': domain,
                'level': level,
                'language': 'en',
                'num_segments': len(segments),
                'num_relations': len(rst_relations)
            },
            'segments': segments,
            'rst_relations': rst_relations
        }
        
        # Mettre à jour stats
        self.stats['total_articles'] += 1
        self.stats['total_segments'] += len(segments)
        self.stats['total_relations'] += len(rst_relations)
        
        return document
    
    def _clean_wikipedia_text(self, text: str) -> str:
        """Nettoie le texte Wikipedia"""
        # Supprimer sections non pertinentes
        sections_to_remove = [
            'See also', 'References', 'External links',
            'Notes', 'Bibliography', 'Further reading'
        ]
        
        for section in sections_to_remove:
            pattern = f"==\\s*{section}\\s*==.*"
            text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Nettoyer markdown Wikipedia
        text = re.sub(r'={2,}', '', text)  # Titres
        text = re.sub(r'\[\[.*?\|(.*?)\]\]', r'\1', text)  # Liens [[page|texte]]
        text = re.sub(r'\[\[(.*?)\]\]', r'\1', text)  # Liens [[page]]
        text = re.sub(r'\[http.*?\]', '', text)  # Liens externes
        text = re.sub(r'\{\{.*?\}\}', '', text)  # Templates
        
        # Normaliser espaces
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def _infer_nucleus(self, relation: str) -> str:
        """
        Infère la position du nucleus selon la relation RST
        
        Basé sur les conventions RST :
        - elaboration, example, explanation → nucleus = left
        - background, purpose, condition → nucleus = right
        - contrast, comparison, joint → both (mais on met left par défaut)
        """
        relation_lower = relation.lower()
        
        # Nucleus à droite (segment 2 est plus important)
        if any(r in relation_lower for r in [
            'background', 'purpose', 'motivation', 'enablement',
            'condition', 'circumstance', 'preparation'
        ]):
            return 'right'
        
        # Par défaut : nucleus à gauche (segment 1 est plus important)
        return 'left'
    
    def build_corpus_from_topics(self, topics_dict: Dict):
        """
        Construit le corpus à partir de la liste de topics
        
        Args:
            topics_dict: Structure {domain: {level: [(title, max_segs), ...]}}
        """
        print("\n" + "=" * 70)
        print(" CONSTRUCTION DU CORPUS")
        print("=" * 70)
        
        total_topics = sum(
            len(articles)
            for domain_levels in topics_dict.values()
            for articles in domain_levels.values()
        )
        
        print(f"\n📚 Articles à traiter : {total_topics}")
        
        pbar = tqdm(total=total_topics, desc="Traitement articles")
        
        for domain, levels in topics_dict.items():
            for level, articles in levels.items():
                for page_title, max_segs in articles:
                    pbar.set_description(f"[{domain}/{level}] {page_title}")
                    
                    doc = self.download_and_process_article(
                        page_title=page_title,
                        domain=domain,
                        level=level,
                        max_segments=max_segs
                    )
                    
                    if doc:
                        self.corpus.append(doc)
                    
                    pbar.update(1)
        
        pbar.close()
    
    def save_corpus(self, output_file: str):
        """Sauvegarde le corpus"""
        print("\n" + "=" * 70)
        print(" SAUVEGARDE DU CORPUS")
        print("=" * 70)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarder corpus complet
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.corpus, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Corpus sauvegardé : {output_path}")
        
        # Statistiques finales
        self._print_statistics()
    
    def _print_statistics(self):
        """Affiche statistiques détaillées"""
        from collections import Counter
        
        print("\n" + "=" * 70)
        print(" 📊 STATISTIQUES FINALES")
        print("=" * 70)
        
        print(f"\n📄 Documents :")
        print(f"   • Succès    : {self.stats['total_articles']}")
        print(f"   • Échecs    : {self.stats['failed_articles']}")
        print(f"   • Total     : {self.stats['total_articles'] + self.stats['failed_articles']}")
        
        print(f"\n📦 Contenu :")
        print(f"   • Segments  : {self.stats['total_segments']}")
        print(f"   • Relations RST : {self.stats['total_relations']}")
        
        if self.stats['total_segments'] > 0:
            avg_segs = self.stats['total_segments'] / self.stats['total_articles']
            print(f"   • Moy. segments/doc : {avg_segs:.1f}")
        
        if self.stats['total_relations'] > 0:
            avg_rels = self.stats['total_relations'] / self.stats['total_articles']
            print(f"   • Moy. relations/doc : {avg_rels:.1f}")
        
        # Distribution par domaine/niveau
        domains = Counter(doc['metadata']['domain'] for doc in self.corpus)
        levels = Counter(doc['metadata']['level'] for doc in self.corpus)
        
        print(f"\n🗂️  Par domaine :")
        for domain, count in domains.most_common():
            print(f"   • {domain:20s} : {count:3d} articles")
        
        print(f"\n📊 Par niveau :")
        for level, count in levels.most_common():
            print(f"   • {level:15s} : {count:3d} articles")
        
        # Distribution relations RST
        all_relations = []
        for doc in self.corpus:
            for rel in doc['rst_relations']:
                all_relations.append(rel['relation'])
        
        if all_relations:
            rel_counts = Counter(all_relations)
            print(f"\n🔗 Top 10 Relations RST :")
            for i, (rel, count) in enumerate(rel_counts.most_common(10), 1):
                pct = (count / len(all_relations)) * 100
                print(f"   {i:2d}. {rel:30s} : {count:4d} ({pct:5.1f}%)")


# ============================================================================
# SCRIPT PRINCIPAL
# ============================================================================

def main():
    """Fonction principale"""
    print("""
╔════════════════════════════════════════════════════════════════╗
║   CONSTRUCTION CORPUS WIKIPEDIA AVEC RELATIONS RST             ║
╚════════════════════════════════════════════════════════════════╝
""")
    
    # Vérifier dépendances
    try:
        import wikipediaapi
    except ImportError:
        print("❌ Module manquant : wikipedia-api")
        print("\n💡 Installation :")
        print("   pip install wikipedia-api")
        sys.exit(1)
    
    # Vérifier modèle RST
    if not Path(CONFIG['RST_MODEL_PATH']).exists():
        print(f"❌ Modèle RST introuvable : {CONFIG['RST_MODEL_PATH']}")
        print("\n💡 Entraînez d'abord le modèle :")
        print("   python fine_tune_bert_fused.py")
        sys.exit(1)
    
    # Initialiser builder
    builder = WikipediaRSTCorpusBuilder(
        rst_model_path=CONFIG['RST_MODEL_PATH']
    )
    
    # Construire corpus
    builder.build_corpus_from_topics(WIKIPEDIA_TOPICS)
    
    # Sauvegarder
    output_file = CONFIG['OUTPUT_DIR'] / CONFIG['OUTPUT_FILE']
    builder.save_corpus(str(output_file))
    
    print("\n" + "=" * 70)
    print(" ✅ CORPUS WIKIPEDIA AVEC RST TERMINÉ !")
    print("=" * 70)
    
    print(f"\n📁 Fichier généré : {output_file}")
    
    print("\n🎯 PROCHAINES ÉTAPES :")
    print("   1. Créer index sémantique :")
    print("      python build_semantic_index_v3.py")
    print()
    print("   2. Composer documents personnalisés :")
    print("      python document_composer_hierarchical.py")
    print()


if __name__ == "__main__":
    main()