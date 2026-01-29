"""
multi_level_segmenter.py
========================
Segmenteur intelligent multi-niveaux pour e-learning

Modes :
  - 'fine'        : EDUs courtes (pour BERT training)
  - 'pedagogical' : Paragraphes (pour documents e-learning) ⭐
  - 'hybrid'      : Mix des deux
"""

import re
import spacy
from typing import List, Dict, Optional
from pathlib import Path

class MultiLevelSegmenter:
    """
    Segmenteur adaptatif pour e-learning
    """
    
    # Marqueurs de discours pour détection de clauses
    DISCOURSE_MARKERS = [
        'because', 'although', 'while', 'when', 'if', 'since',
        'unless', 'whereas', 'though', 'as', 'after', 'before',
        'until', 'once', 'whenever', 'wherever', 'however',
        'moreover', 'furthermore', 'nevertheless', 'therefore',
        'consequently', 'meanwhile', 'instead', 'otherwise'
    ]
    
    def __init__(self, mode='pedagogical', min_words_para=50, max_words_para=300):
        """
        Args:
            mode: 'fine', 'pedagogical', 'hybrid'
            min_words_para: Minimum de mots par paragraphe
            max_words_para: Maximum de mots par paragraphe
        """
        self.mode = mode
        self.min_words = min_words_para
        self.max_words = max_words_para
        self.nlp = None
        
        print(f"✓ Segmenteur initialisé (mode: {mode})")
    
    def _load_spacy(self):
        """Charge spaCy seulement si nécessaire (mode fine)"""
        if self.nlp is None and self.mode == 'fine':
            try:
                self.nlp = spacy.load('en_core_web_sm')
                print("  ✓ spaCy chargé")
            except:
                print("  ⚠️ spaCy non disponible, utilisation segmentation simple")
                self.mode = 'pedagogical'
    
    def segment_document(self, text: str) -> List[Dict]:
        """
        Segmente un document selon le mode choisi
        
        Args:
            text: Texte à segmenter
            
        Returns:
            Liste de segments avec métadonnées
        """
        if self.mode == 'fine':
            return self._segment_fine(text)
        elif self.mode == 'pedagogical':
            return self._segment_pedagogical(text)
        else:  # hybrid
            return self._segment_hybrid(text)
    
    def _segment_pedagogical(self, text: str) -> List[Dict]:
        """
        Segmentation PÉDAGOGIQUE par paragraphes
        ⭐ RECOMMANDÉ POUR E-LEARNING
        """
        segments = []
        
        # Méthode 1 : Détecter paragraphes existants (double saut de ligne)
        raw_paragraphs = re.split(r'\n\s*\n+', text.strip())
        
        # Si pas de paragraphes marqués, créer artificiellement
        if len(raw_paragraphs) == 1:
            raw_paragraphs = self._create_paragraphs_from_sentences(text)
        
        # Traiter chaque paragraphe
        for i, para in enumerate(raw_paragraphs):
            para = para.strip()
            if not para:
                continue
            
            word_count = len(para.split())
            
            # Ignorer paragraphes trop courts (titres, etc.)
            if word_count < 20:
                continue
            
            # Si paragraphe trop long, découper
            if word_count > self.max_words:
                sub_paras = self._split_long_paragraph(para)
                for sub_para in sub_paras:
                    segments.append(self._create_segment(sub_para, i, 'paragraph'))
            else:
                segments.append(self._create_segment(para, i, 'paragraph'))
        
        # Filtrer segments trop courts
        segments = [s for s in segments if s['length'] >= self.min_words]
        
        return segments
    
    def _segment_fine(self, text: str) -> List[Dict]:
        """Segmentation FINE en EDUs (pour BERT training)"""
        self._load_spacy()
        
        if self.nlp is None:
            # Fallback : segmentation par phrases
            return self._segment_by_sentences(text)
        
        doc = self.nlp(text)
        segments = []
        
        for sent in doc.sents:
            # Détecter clauses dans la phrase
            clauses = self._split_into_clauses(sent.text)
            
            for clause in clauses:
                if len(clause.split()) >= 5:  # Min 5 mots
                    segments.append(self._create_segment(clause, len(segments), 'edu'))
        
        return segments
    
    def _segment_hybrid(self, text: str) -> List[Dict]:
        """Segmentation HYBRIDE (paragraphes + EDUs internes)"""
        paragraphs = self._segment_pedagogical(text)
        
        # Ajouter info EDUs pour chaque paragraphe
        for para in paragraphs:
            # Compter EDUs internes
            edus = self._split_into_clauses(para['text'])
            para['num_edus'] = len(edus)
            para['edus'] = edus
        
        return paragraphs
    
    def _create_paragraphs_from_sentences(self, text: str) -> List[str]:
        """
        Crée des paragraphes artificiels en groupant des phrases
        Stratégie : 3-5 phrases par paragraphe
        """
        # Découper en phrases
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        
        paragraphs = []
        current_para = []
        current_words = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_words = len(sentence.split())
            
            # Ajouter à paragraphe actuel
            current_para.append(sentence)
            current_words += sentence_words
            
            # Créer nouveau paragraphe si :
            # - 3+ phrases ET 80+ mots
            # - OU 150+ mots
            if (len(current_para) >= 3 and current_words >= 80) or current_words >= 150:
                paragraphs.append(' '.join(current_para))
                current_para = []
                current_words = 0
        
        # Ajouter dernier paragraphe
        if current_para:
            paragraphs.append(' '.join(current_para))
        
        return paragraphs
    
    def _split_long_paragraph(self, paragraph: str) -> List[str]:
        """Découpe un paragraphe trop long"""
        sentences = re.split(r'(?<=[.!?])\s+', paragraph)
        
        sub_paragraphs = []
        current = []
        current_words = 0
        
        for sentence in sentences:
            sentence_words = len(sentence.split())
            
            if current_words + sentence_words > self.max_words and current:
                sub_paragraphs.append(' '.join(current))
                current = [sentence]
                current_words = sentence_words
            else:
                current.append(sentence)
                current_words += sentence_words
        
        if current:
            sub_paragraphs.append(' '.join(current))
        
        return sub_paragraphs
    
    def _split_into_clauses(self, text: str) -> List[str]:
        """Découpe texte en clauses (EDUs)"""
        clauses = [text]
        
        # Chercher marqueurs de discours
        for marker in self.DISCOURSE_MARKERS:
            new_clauses = []
            for clause in clauses:
                # Split sur le marqueur
                pattern = rf'\s+\b{marker}\b\s+'
                parts = re.split(pattern, clause, maxsplit=1, flags=re.IGNORECASE)
                
                if len(parts) == 2:
                    new_clauses.append(parts[0].strip())
                    new_clauses.append(f"{marker} {parts[1]}".strip())
                else:
                    new_clauses.append(clause)
            
            clauses = new_clauses
        
        return [c for c in clauses if c.strip()]
    
    def _segment_by_sentences(self, text: str) -> List[Dict]:
        """Segmentation simple par phrases (fallback)"""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        segments = []
        
        for i, sent in enumerate(sentences):
            sent = sent.strip()
            if len(sent.split()) >= 5:
                segments.append(self._create_segment(sent, i, 'sentence'))
        
        return segments
    
    def _create_segment(self, text: str, position: int, seg_type: str) -> Dict:
        """Crée un objet segment avec métadonnées"""
        words = text.split()
        sentences = len(re.split(r'[.!?]+', text))
        
        return {
            'text': text,
            'type': seg_type,
            'length': len(words),
            'sentences': sentences,
            'position': position,
            'level': self.mode
        }


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def segment_text(text: str, mode='pedagogical', 
                 min_words=50, max_words=300) -> List[str]:
    """
    Interface simple pour segmentation
    
    Args:
        text: Texte à segmenter
        mode: 'pedagogical' (défaut), 'fine', 'hybrid'
        min_words: Minimum mots par segment
        max_words: Maximum mots par segment
    
    Returns:
        Liste de textes segmentés
    """
    segmenter = MultiLevelSegmenter(mode=mode, 
                                    min_words_para=min_words,
                                    max_words_para=max_words)
    
    segments = segmenter.segment_document(text)
    
    return [seg['text'] for seg in segments]


def demo():
    """Démonstration"""
    text = """
Bubble sort is a simple sorting algorithm that works by repeatedly 
comparing adjacent elements. The algorithm gets its name because 
smaller elements gradually bubble to the top of the list. While easy 
to understand, bubble sort has O(n²) time complexity, making it 
inefficient for large datasets.

In contrast, quick sort uses a divide-and-conquer approach. It 
selects a pivot element and partitions the array around this pivot, 
placing smaller elements to the left and larger ones to the right. 
This recursive strategy provides O(n log n) average performance.

For educational purposes, bubble sort is valuable because it 
demonstrates fundamental sorting concepts. However, in production 
systems, more efficient algorithms like quick sort or merge sort 
are preferred since they handle large datasets much better.
"""
    
    print("="*70)
    print(" SEGMENTATION PÉDAGOGIQUE (Paragraphes)")
    print("="*70)
    
    segments = segment_text(text, mode='pedagogical')
    
    for i, seg in enumerate(segments, 1):
        print(f"\n📝 Segment {i} ({len(seg.split())} mots):")
        print(f"   {seg[:100]}...")
    
    print(f"\n📊 Total : {len(segments)} segments pédagogiques")
    print(f"✅ Prêt pour génération de documents e-learning !")


if __name__ == "__main__":
    demo()