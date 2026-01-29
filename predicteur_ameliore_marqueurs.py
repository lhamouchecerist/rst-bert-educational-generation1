#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prédicteur RST Amélioré avec Détection de Marqueurs Discursifs
===============================================================

Ce module améliore la prédiction RST inter-paragraphes en combinant :
1. Les EDUs de frontière (approche de base)
2. La détection de marqueurs discursifs au début des paragraphes
3. Un système de vote/combinaison des deux approches

Résout le problème du biais vers "elaboration-additional" observé dans
la version de base (33.3% → objectif > 50%).
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
import pickle
import re
from typing import Dict, List, Tuple, Optional
import numpy as np


class MarqueurDiscursif:
    """
    Base de données des marqueurs discursifs et leurs relations RST associées.
    """
    
    # Marqueurs classés par relation RST
    MARQUEURS = {
        'adversative-antithesis': [
            'However', 'Nevertheless', 'Nonetheless', 'But', 'Yet', 
            'On the contrary', 'In contrast', 'Conversely', 'Rather',
            'Instead', 'Unlike', 'While', 'Whereas', 'Although', 'Though',
            'Even though', 'Despite', 'In spite of', 'Contrary to'
        ],
        'adversative-concession': [
            'Admittedly', 'Granted', 'Of course', 'Certainly', 'True',
            'To be sure', 'Even so', 'Still', 'All the same'
        ],
        'causal-cause': [
            'Because', 'Since', 'As', 'Given that', 'Due to', 
            'Owing to', 'For', 'The reason is', 'On account of'
        ],
        'causal-result': [
            'Therefore', 'Thus', 'Hence', 'Consequently', 'As a result',
            'Accordingly', 'So', 'For this reason', 'It follows that',
            'This leads to', 'This results in', 'This means'
        ],
        'comparison-contrast': [
            'Similarly', 'Likewise', 'In the same way', 'Compared to',
            'In comparison', 'By contrast', 'On the other hand',
            'Alternatively', 'Differently'
        ],
        'temporal-sequence': [
            'First', 'Second', 'Third', 'Then', 'Next', 'Subsequently',
            'Afterwards', 'Finally', 'Eventually', 'Later', 'Previously',
            'Before', 'After', 'Meanwhile', 'During', 'Following'
        ],
        'elaboration-additional': [
            'Furthermore', 'Moreover', 'In addition', 'Additionally',
            'Also', 'Besides', 'What is more', 'Not only', 'Plus'
        ],
        'explanation-evidence': [
            'For example', 'For instance', 'Such as', 'Namely',
            'To illustrate', 'As evidence', 'This is shown by',
            'Consider', 'Take for example'
        ],
        'explanation-justify': [
            'In fact', 'Indeed', 'Actually', 'The evidence shows',
            'Research indicates', 'Studies show', 'Data suggests'
        ],
        'purpose-goal': [
            'To', 'In order to', 'So that', 'For the purpose of',
            'With the aim of', 'To achieve', 'To address', 'To solve',
            'To overcome', 'To mitigate'
        ],
        'context-background': [
            'Historically', 'Traditionally', 'Originally', 'Initially',
            'In the past', 'Before', 'Prior to', 'Background'
        ],
        'contingency-condition': [
            'If', 'Unless', 'Provided that', 'Assuming', 'Given',
            'In case', 'When', 'Whenever', 'Should'
        ],
        'restatement-partial': [
            'In other words', 'That is', 'Namely', 'Put differently',
            'To put it another way', 'This means', 'Essentially'
        ],
        'evaluation-comment': [
            'Importantly', 'Significantly', 'Notably', 'Interestingly',
            'Surprisingly', 'Unfortunately', 'Fortunately', 'Crucially',
            'Remarkably', 'Critically'
        ],
        'mode-means': [
            'By', 'Through', 'Via', 'Using', 'With', 'By means of',
            'Through the use of', 'Leveraging', 'Employing', 'Utilizing'
        ]
    }
    
    @classmethod
    def detecter_marqueur(cls, texte: str) -> Tuple[Optional[str], float]:
        """
        Détecte le marqueur discursif au début du texte.
        
        Returns:
            Tuple (relation_rst, confiance) ou (None, 0.0) si aucun marqueur
        """
        # Nettoyer le texte
        texte_clean = texte.strip()
        
        # Chercher dans chaque catégorie
        for relation, marqueurs in cls.MARQUEURS.items():
            for marqueur in marqueurs:
                # Vérifier si le texte commence par ce marqueur
                pattern = rf'^{re.escape(marqueur)}[,\s]'
                if re.match(pattern, texte_clean, re.IGNORECASE):
                    # Confiance basée sur la longueur du marqueur (plus long = plus spécifique)
                    confiance = min(0.95, 0.7 + len(marqueur) * 0.02)
                    return relation, confiance
        
        return None, 0.0
    
    @classmethod
    def get_marqueurs_for_relation(cls, relation: str) -> List[str]:
        """Retourne les marqueurs associés à une relation."""
        return cls.MARQUEURS.get(relation, [])


class EDUSegmenter:
    """Segmenteur d'EDUs basique."""
    
    def segmenter(self, texte: str) -> List[str]:
        """
        Segmente un paragraphe en EDUs.
        Version simplifiée basée sur la ponctuation.
        """
        # Patterns de segmentation
        patterns = [
            r'(?<=[.!?])\s+(?=[A-Z])',  # Fin de phrase
            r'(?<=,)\s+(?=(?:which|that|who|because|although|while|if|when|where)\s)',  # Clauses
            r'(?<=;)\s+',  # Point-virgule
            r'(?<=:)\s+(?=[A-Z])',  # Deux-points
        ]
        
        # Segmenter
        edus = [texte]
        for pattern in patterns:
            new_edus = []
            for edu in edus:
                parts = re.split(pattern, edu)
                new_edus.extend([p.strip() for p in parts if p.strip()])
            edus = new_edus
        
        # Filtrer les EDUs trop courts
        edus = [edu for edu in edus if len(edu.split()) >= 5]
        
        # Si aucune segmentation, retourner le texte entier
        if not edus:
            edus = [texte]
        
        return edus


class PredicteurRSTAmeliore:
    """
    Prédicteur RST amélioré combinant :
    - Détection de marqueurs discursifs
    - EDUs de frontière
    - Premiers mots du paragraphe
    """
    
    def __init__(self, model_path: str = 'bert_rst_fused_model'):
        """
        Initialise le prédicteur.
        
        Args:
            model_path: Chemin vers le modèle BERT-RST
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.segmenteur = EDUSegmenter()
        
        # Charger le modèle BERT-RST
        self._load_model()
        
    def _load_model(self):
        """Charge le modèle BERT-RST."""
        print(f"🔧 Chargement du modèle depuis {self.model_path}...")
        
        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
        self.model = BertForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Charger le label encoder
        with open(f'{self.model_path}/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        self.relations = list(self.label_encoder.classes_)
        print(f"   ✅ Modèle chargé ({len(self.relations)} relations)")
    
    def _predict_bert(self, text1: str, text2: str) -> Tuple[str, float]:
        """
        Prédiction BERT-RST de base.
        
        Args:
            text1: Premier texte (EDU ou segment)
            text2: Second texte
            
        Returns:
            Tuple (relation, confiance)
        """
        # Format d'entrée du modèle
        input_text = f"{text1} [SEP] {text2}"
        
        # Tokenisation
        inputs = self.tokenizer(
            input_text,
            return_tensors='pt',
            truncation=True,
            max_length=128,
            padding='max_length'
        ).to(self.device)
        
        # Prédiction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_idx].item()
        
        relation = self.label_encoder.inverse_transform([pred_idx])[0]
        return str(relation), confidence
    
    def predire_relation(self, para1: str, para2: str, 
                         strategie: str = 'hybride') -> Dict:
        """
        Prédit la relation RST entre deux paragraphes.
        
        Args:
            para1: Premier paragraphe
            para2: Second paragraphe
            strategie: 'marqueurs', 'edus', 'premiers_mots', ou 'hybride'
            
        Returns:
            Dict avec relation, confiance, et détails
        """
        resultats = {}
        
        # 1. Détection de marqueurs discursifs
        marqueur_relation, marqueur_conf = MarqueurDiscursif.detecter_marqueur(para2)
        resultats['marqueurs'] = {
            'relation': marqueur_relation,
            'confiance': marqueur_conf
        }
        
        # 2. EDUs de frontière
        edus_para1 = self.segmenteur.segmenter(para1)
        edus_para2 = self.segmenteur.segmenter(para2)
        edu_fin = edus_para1[-1]
        edu_debut = edus_para2[0]
        
        edu_relation, edu_conf = self._predict_bert(edu_fin, edu_debut)
        resultats['edus_frontiere'] = {
            'relation': edu_relation,
            'confiance': edu_conf,
            'edu1': edu_fin,
            'edu2': edu_debut
        }
        
        # 3. Premiers mots (20 premiers mots de chaque paragraphe)
        mots_fin_para1 = ' '.join(para1.split()[-20:])
        mots_debut_para2 = ' '.join(para2.split()[:20])
        
        premiers_mots_relation, premiers_mots_conf = self._predict_bert(
            mots_fin_para1, mots_debut_para2
        )
        resultats['premiers_mots'] = {
            'relation': premiers_mots_relation,
            'confiance': premiers_mots_conf
        }
        
        # 4. Décision finale selon la stratégie
        if strategie == 'marqueurs':
            if marqueur_relation:
                final_relation = marqueur_relation
                final_conf = marqueur_conf
            else:
                final_relation = edu_relation
                final_conf = edu_conf
        
        elif strategie == 'edus':
            final_relation = edu_relation
            final_conf = edu_conf
        
        elif strategie == 'premiers_mots':
            final_relation = premiers_mots_relation
            final_conf = premiers_mots_conf
        
        elif strategie == 'hybride':
            # Combinaison intelligente
            if marqueur_relation and marqueur_conf > 0.8:
                # Marqueur fort détecté → utiliser directement
                final_relation = marqueur_relation
                final_conf = marqueur_conf
            elif marqueur_relation and marqueur_conf > 0.7:
                # Marqueur moyen → vérifier cohérence avec BERT
                if marqueur_relation == premiers_mots_relation:
                    final_relation = marqueur_relation
                    final_conf = (marqueur_conf + premiers_mots_conf) / 2
                else:
                    # Conflit → préférer le marqueur mais baisser confiance
                    final_relation = marqueur_relation
                    final_conf = marqueur_conf * 0.8
            else:
                # Pas de marqueur → vote entre EDUs et premiers mots
                if edu_relation == premiers_mots_relation:
                    final_relation = edu_relation
                    final_conf = (edu_conf + premiers_mots_conf) / 2
                else:
                    # Conflit → prendre celui avec la plus haute confiance
                    if edu_conf > premiers_mots_conf:
                        final_relation = edu_relation
                        final_conf = edu_conf * 0.9
                    else:
                        final_relation = premiers_mots_relation
                        final_conf = premiers_mots_conf * 0.9
        
        else:
            raise ValueError(f"Stratégie inconnue: {strategie}")
        
        resultats['final'] = {
            'relation': final_relation,
            'confiance': final_conf,
            'strategie': strategie
        }
        
        return resultats
    
    def evaluer_corpus(self, annotations: List[Dict]) -> Dict:
        """
        Évalue le prédicteur sur un corpus annoté.
        
        Args:
            annotations: Liste de dicts avec 'para1', 'para2', 'gold_relation'
            
        Returns:
            Métriques d'évaluation détaillées
        """
        resultats = {
            'par_strategie': {},
            'details': []
        }
        
        strategies = ['marqueurs', 'edus', 'premiers_mots', 'hybride']
        
        for strategie in strategies:
            correct = 0
            total = len(annotations)
            erreurs = []
            
            for i, annot in enumerate(annotations):
                pred = self.predire_relation(
                    annot['para1'], 
                    annot['para2'],
                    strategie=strategie
                )
                
                pred_relation = pred['final']['relation']
                gold_relation = annot['gold_relation']
                
                if pred_relation == gold_relation:
                    correct += 1
                else:
                    erreurs.append({
                        'paire': i + 1,
                        'gold': gold_relation,
                        'pred': pred_relation
                    })
                
                if strategie == 'hybride':
                    resultats['details'].append({
                        'paire': i + 1,
                        'gold': gold_relation,
                        'predictions': pred,
                        'correct': pred_relation == gold_relation
                    })
            
            precision = correct / total if total > 0 else 0
            resultats['par_strategie'][strategie] = {
                'precision': precision,
                'correct': correct,
                'total': total,
                'erreurs': erreurs
            }
        
        return resultats


def charger_corpus_csv(fichier: str) -> List[Dict]:
    """
    Charge un corpus de test depuis un fichier CSV.
    
    Args:
        fichier: Chemin vers le fichier CSV
        
    Returns:
        Liste de dictionnaires avec para1, para2, gold_relation
    """
    import csv
    
    annotations = []
    with open(fichier, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            annotations.append({
                'para1': row['para1'],
                'para2': row['para2'],
                'gold_relation': row['gold_relation']
            })
    
    return annotations


def generer_rapport(resultats: Dict) -> str:
    """
    Génère un rapport textuel des résultats.
    
    Args:
        resultats: Dict retourné par evaluer_corpus()
        
    Returns:
        Rapport formaté
    """
    rapport = []
    rapport.append("=" * 70)
    rapport.append("RAPPORT D'ÉVALUATION - PRÉDICTEUR RST AMÉLIORÉ")
    rapport.append("=" * 70)
    rapport.append("")
    
    # Comparaison des stratégies
    rapport.append("📊 COMPARAISON DES STRATÉGIES")
    rapport.append("-" * 70)
    
    strategies_sorted = sorted(
        resultats['par_strategie'].items(),
        key=lambda x: x[1]['precision'],
        reverse=True
    )
    
    for i, (strategie, metrics) in enumerate(strategies_sorted):
        emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        rapport.append(
            f"{emoji} {strategie:15s} : {metrics['precision']*100:6.2f}% "
            f"({metrics['correct']}/{metrics['total']})"
        )
    
    rapport.append("")
    
    # Meilleure stratégie
    best_strategie = strategies_sorted[0][0]
    best_precision = strategies_sorted[0][1]['precision']
    
    rapport.append("🎯 MEILLEURE STRATÉGIE")
    rapport.append("-" * 70)
    rapport.append(f"   {best_strategie} avec {best_precision*100:.2f}% de précision")
    rapport.append("")
    
    # Amélioration par rapport à la baseline (EDUs seuls)
    baseline = resultats['par_strategie']['edus']['precision']
    if best_strategie != 'edus':
        improvement = (best_precision - baseline) / baseline * 100
        rapport.append(f"   Amélioration vs EDUs seuls: +{improvement:.1f}%")
    rapport.append("")
    
    # Analyse détaillée de la stratégie hybride
    rapport.append("🔍 DÉTAILS DE LA STRATÉGIE HYBRIDE")
    rapport.append("-" * 70)
    
    marqueurs_utilisés = 0
    edus_utilisés = 0
    premiers_mots_utilisés = 0
    
    for detail in resultats['details']:
        preds = detail['predictions']
        final = preds['final']['relation']
        
        if (preds['marqueurs']['relation'] and 
            preds['marqueurs']['relation'] == final):
            marqueurs_utilisés += 1
        elif preds['edus_frontiere']['relation'] == final:
            edus_utilisés += 1
        elif preds['premiers_mots']['relation'] == final:
            premiers_mots_utilisés += 1
    
    total = len(resultats['details'])
    rapport.append(f"   Marqueurs discursifs utilisés: {marqueurs_utilisés}/{total}")
    rapport.append(f"   EDUs de frontière utilisés: {edus_utilisés}/{total}")
    rapport.append(f"   Premiers mots utilisés: {premiers_mots_utilisés}/{total}")
    rapport.append("")
    
    # Erreurs fréquentes
    rapport.append("❌ ERREURS DE LA STRATÉGIE HYBRIDE")
    rapport.append("-" * 70)
    
    erreurs = resultats['par_strategie']['hybride']['erreurs']
    if erreurs:
        confusion = {}
        for err in erreurs:
            key = f"{err['gold']} → {err['pred']}"
            confusion[key] = confusion.get(key, 0) + 1
        
        for key, count in sorted(confusion.items(), key=lambda x: x[1], reverse=True):
            rapport.append(f"   {key} : {count} fois")
    else:
        rapport.append("   Aucune erreur ! 🎉")
    
    rapport.append("")
    
    # Détails par paire
    rapport.append("📋 RÉSULTATS PAR PAIRE (stratégie hybride)")
    rapport.append("-" * 70)
    
    for detail in resultats['details']:
        paire = detail['paire']
        gold = detail['gold']
        pred = detail['predictions']['final']['relation']
        conf = detail['predictions']['final']['confiance']
        correct = "✅" if detail['correct'] else "❌"
        
        marqueur = detail['predictions']['marqueurs']['relation'] or "Aucun"
        
        rapport.append(f"Paire {paire:2d} {correct}")
        rapport.append(f"   Gold: {gold}")
        rapport.append(f"   Pred: {pred} (conf: {conf:.3f})")
        rapport.append(f"   Marqueur détecté: {marqueur}")
        rapport.append("")
    
    # Verdict final
    rapport.append("=" * 70)
    rapport.append("VERDICT FINAL")
    rapport.append("=" * 70)
    
    if best_precision >= 0.6:
        verdict = "✅ EXCELLENT - L'approche est viable pour la thèse !"
    elif best_precision >= 0.5:
        verdict = "✅ BON - Résultats prometteurs, à affiner"
    elif best_precision >= 0.4:
        verdict = "⚠️ MITIGÉ - Amélioration nécessaire"
    else:
        verdict = "❌ INSUFFISANT - Approche à revoir"
    
    rapport.append(verdict)
    rapport.append(f"Précision: {best_precision*100:.2f}% (stratégie: {best_strategie})")
    
    return "\n".join(rapport)


def main():
    """Fonction principale pour tester le prédicteur amélioré."""
    print("=" * 70)
    print("TEST DU PRÉDICTEUR RST AMÉLIORÉ")
    print("=" * 70)
    
    # Charger le modèle
    predicteur = PredicteurRSTAmeliore('bert_rst_fused_model')
    
    # Charger le corpus de test
    print("\n📂 Chargement du corpus de test...")
    try:
        annotations = charger_corpus_csv('corpus_test_rst_clean.csv')
        print(f"   ✅ {len(annotations)} paires chargées")
    except FileNotFoundError:
        print("   ❌ Fichier corpus_test_rst_clean.csv non trouvé !")
        print("   Créez-le ou spécifiez le bon chemin.")
        return
    
    # Évaluer
    print("\n🔬 Évaluation en cours...")
    resultats = predicteur.evaluer_corpus(annotations)
    
    # Générer le rapport
    rapport = generer_rapport(resultats)
    print("\n" + rapport)
    
    # Sauvegarder le rapport
    with open('rapport_predicteur_ameliore.txt', 'w', encoding='utf-8') as f:
        f.write(rapport)
    print(f"\n💾 Rapport sauvegardé dans 'rapport_predicteur_ameliore.txt'")


if __name__ == "__main__":
    main()
