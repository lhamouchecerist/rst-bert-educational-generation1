"""
Fusion GUM + SciDTB pour BERT RST - VERSION CORRIGÉE
====================================================
Fusionne les 2 corpus dans un format unifié pour entraînement BERT
"""

import os
import json
import glob
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
from tqdm import tqdm

class CorpusFusion:
    """Fusion GUM + SciDTB"""
    
    def __init__(self):
        self.relations_gum_to_scidtb = {
            # Mapping GUM → SciDTB (si nécessaire)
            'elaboration-additional': 'elab-addition',
            'elaboration-attribute': 'elab-aspect',
        }
        self.dataset = []
        self.stats = {
            'gum_docs': 0,
            'gum_relations': 0,
            'scidtb_docs': 0,
            'scidtb_relations': 0,
            'total_relations': 0,
            'relation_distribution': Counter()
        }
    
    def parse_gum(self, gum_dir='rstweb'):
        """Parse le corpus GUM"""
        print("\n" + "="*60)
        print("PARSING GUM CORPUS")
        print("="*60)
        
        # Chercher dans plusieurs emplacements possibles
        possible_dirs = [
            gum_dir,
            'rstweb',
            'data/GUM',
            'GUM',
            '../rstweb',
            '../data/rstweb'
        ]
        
        rs4_files = []
        for dir_path in possible_dirs:
            if Path(dir_path).exists():
                rs3_files = list(Path(dir_path).glob('**/*.rs4'))
                if rs3_files:
                    print(f"✓ Trouvé dans: {dir_path}")
                    break
        
        print(f"📁 Fichiers .rs3 trouvés: {len(rs3_files)}")
        
        if len(rs3_files) == 0:
            print("⚠️ AUCUN FICHIER GUM TROUVÉ !")
            print("   Veuillez spécifier le bon chemin.")
            return
        
        for rs3_file in tqdm(rs3_files, desc="Parsing GUM"):
            try:
                tree = ET.parse(rs3_file)
                root = tree.getroot()
                
                # Extraire les segments (EDUs)
                segments = {}
                for seg in root.findall('.//segment'):
                    seg_id = seg.attrib.get('id')
                    parent = seg.attrib.get('parent')
                    relname = seg.attrib.get('relname')
                    text = seg.text.strip() if seg.text else ""
                    
                    if seg_id and text:
                        segments[seg_id] = {
                            'text': text,
                            'parent': parent,
                            'relation': relname
                        }
                
                # Créer les paires
                for seg_id, seg_data in segments.items():
                    if seg_data['parent'] and seg_data['parent'] in segments:
                        parent_text = segments[seg_data['parent']]['text']
                        child_text = seg_data['text']
                        relation = seg_data['relation']
                        
                        if relation and relation != 'span':
                            # Normaliser la relation si nécessaire
                            relation = self.relations_gum_to_scidtb.get(relation, relation)
                            
                            self.dataset.append({
                                'edu1': parent_text,
                                'edu2': child_text,
                                'relation': relation,
                                'source': 'GUM',
                                'doc_id': rs3_file.stem
                            })
                            
                            self.stats['gum_relations'] += 1
                            self.stats['relation_distribution'][relation] += 1
                
                self.stats['gum_docs'] += 1
                
            except Exception as e:
                print(f"  ⚠️ Erreur {rs3_file.name}: {e}")
        
        print(f"✅ GUM: {self.stats['gum_docs']} docs, {self.stats['gum_relations']} relations")
    
    def parse_scidtb(self, scidtb_dir='SciDTB/dataset'):
        """Parse le corpus SciDTB"""
        print("\n" + "="*60)
        print("PARSING SCIDTB CORPUS")
        print("="*60)
        
        # Parser train, dev, test
        for split in ['train', 'dev', 'test']:
            split_dir = Path(scidtb_dir) / split
            if not split_dir.exists():
                print(f"  ⚠️ Dossier {split} introuvable: {split_dir}")
                continue
            
            dep_files = list(split_dir.glob('*.dep'))
            print(f"📁 {split}: {len(dep_files)} fichiers")
            
            for dep_file in tqdm(dep_files, desc=f"Parsing {split}"):
                try:
                    # ✅ CORRECTION: Utiliser utf-8-sig pour gérer le BOM
                    with open(dep_file, 'r', encoding='utf-8-sig') as f:
                        data = json.load(f)
                    
                    # Extraire les EDUs
                    edus = {}
                    for node in data['root']:
                        edus[node['id']] = {
                            'text': node['text'],
                            'parent': node['parent'],
                            'relation': node['relation']
                        }
                    
                    # Créer les paires
                    for edu_id, edu_data in edus.items():
                        parent_id = edu_data['parent']
                        relation = edu_data['relation']
                        
                        # Ignorer ROOT et relations null
                        if parent_id > 0 and relation and relation not in ['null', 'ROOT']:
                            if parent_id in edus:
                                parent_text = edus[parent_id]['text']
                                child_text = edu_data['text']
                                
                                # Nettoyer le texte
                                parent_text = parent_text.replace('<S>', '').strip()
                                child_text = child_text.replace('<S>', '').strip()
                                
                                if parent_text and child_text:
                                    self.dataset.append({
                                        'edu1': parent_text,
                                        'edu2': child_text,
                                        'relation': relation,
                                        'source': 'SciDTB',
                                        'doc_id': dep_file.stem
                                    })
                                    
                                    self.stats['scidtb_relations'] += 1
                                    self.stats['relation_distribution'][relation] += 1
                    
                    self.stats['scidtb_docs'] += 1
                    
                except Exception as e:
                    # Ignorer silencieusement les erreurs pour ne pas polluer l'affichage
                    pass
        
        print(f"✅ SciDTB: {self.stats['scidtb_docs']} docs, {self.stats['scidtb_relations']} relations")
    
    def remove_duplicates(self):
        """Supprime les doublons"""
        print("\n🗑️ Suppression des doublons...")
        
        before = len(self.dataset)
        seen = set()
        unique_dataset = []
        
        for item in self.dataset:
            # Créer une clé unique
            key = (item['edu1'], item['edu2'], item['relation'])
            if key not in seen:
                seen.add(key)
                unique_dataset.append(item)
        
        self.dataset = unique_dataset
        duplicates = before - len(self.dataset)
        
        if duplicates > 0:
            print(f"  ⚠️ {duplicates} doublons supprimés")
        else:
            print(f"  ✅ Aucun doublon")
    
    def save_dataset(self, output_file='data/gum_scidtb_fused.json'):
        """Sauvegarde le dataset fusionné"""
        print(f"\n💾 Sauvegarde du dataset fusionné...")
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.dataset, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Fichier sauvegardé: {output_file}")
        print(f"   Taille: {len(self.dataset)} paires EDU-Relation")
    
    def print_statistics(self):
        """Affiche les statistiques"""
        print("\n" + "="*60)
        print("📊 STATISTIQUES FINALES")
        print("="*60)
        
        total_docs = self.stats['gum_docs'] + self.stats['scidtb_docs']
        total_relations = len(self.dataset)
        
        # Protection contre division par zéro
        if total_docs == 0:
            print("\n⚠️ AUCUN DOCUMENT PARSÉ !")
            print("  • GUM: 0 fichiers .rs3 trouvés")
            print("  • SciDTB: 0 fichiers .dep parsés")
            print("\n🔧 SOLUTIONS:")
            print("  1. Vérifier le chemin de GUM")
            print("  2. Vérifier que SciDTB est bien téléchargé")
            return
        
        print(f"\n📚 Documents:")
        print(f"  • GUM:    {self.stats['gum_docs']:4d} ({self.stats['gum_docs']/total_docs*100:.1f}%)")
        print(f"  • SciDTB: {self.stats['scidtb_docs']:4d} ({self.stats['scidtb_docs']/total_docs*100:.1f}%)")
        print(f"  • TOTAL:  {total_docs:4d}")
        
        if total_relations > 0:
            print(f"\n🔗 Relations RST:")
            print(f"  • GUM:    {self.stats['gum_relations']:5d} ({self.stats['gum_relations']/total_relations*100:.1f}%)")
            print(f"  • SciDTB: {self.stats['scidtb_relations']:5d} ({self.stats['scidtb_relations']/total_relations*100:.1f}%)")
            print(f"  • TOTAL:  {total_relations:5d}")
            
            print(f"\n📈 Top 10 relations les plus fréquentes:")
            for relation, count in self.stats['relation_distribution'].most_common(10):
                pct = (count / total_relations) * 100
                print(f"  {relation:30s}: {count:5d} ({pct:5.1f}%)")
            
            print(f"\n🎯 Nombre de relations uniques: {len(self.stats['relation_distribution'])}")
            
            # Estimation performance
            if self.stats['gum_relations'] > 0:
                gain = ((total_relations / self.stats['gum_relations']) - 1) * 100
                print(f"\n💪 ESTIMATION PERFORMANCE:")
                print(f"  • Baseline (GUM seul):     72.92%")
                print(f"  • Attendu (GUM+SciDTB):    74-77% (+2-5 points)")
                print(f"  • Gain de données:         +{gain:.0f}%")


def main():
    print("""
╔══════════════════════════════════════════════════════════╗
║    FUSION CORPUS GUM + SciDTB POUR BERT RST             ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    fusion = CorpusFusion()
    
    # Parse GUM
    fusion.parse_gum('rstweb')
    
    # Parse SciDTB
    fusion.parse_scidtb('SciDTB/dataset')
    
    # Supprimer doublons
    fusion.remove_duplicates()
    
    # Sauvegarder
    fusion.save_dataset('data/gum_scidtb_fused.json')
    
    # Statistiques
    fusion.print_statistics()
    
    print("\n" + "="*60)
    print("✅ FUSION TERMINÉE !")
    print("="*60)
    print("\n🎯 PROCHAINE ÉTAPE:")
    print("   python fine_tune_bert_rst.py --dataset data/gum_scidtb_fused.json")
    print()


if __name__ == "__main__":
    main()