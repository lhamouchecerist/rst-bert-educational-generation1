"""
clean_corpus_properly.py
========================
Nettoyage AGRESSIF du corpus pour améliorer la performance
"""

import json
from collections import Counter

print("="*70)
print("  NETTOYAGE INTELLIGENT DU CORPUS")
print("="*70)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'INPUT_FILE': 'data/gum_scidtb_fused.json',
    'OUTPUT_FILE': 'data/gum_scidtb_cleaned.json',
    
    # Critères de filtrage
    'MIN_EXAMPLES': 30,  # Minimum d'exemples par relation
    
    # Mapping pour fusionner relations similaires
    'MERGE_RELATIONS': {
        # Fusionner toutes les variantes d'elaboration
        'elab-addition': 'elaboration-additional',
        'elab-aspect': 'elaboration-additional',
        'elab-example': 'elaboration-additional',
        'elab-definition': 'elaboration-additional',
        'elab-enum_member': 'elaboration-additional',
        'elab-process_step': 'elaboration-additional',
        
        # Fusionner attributions
        'attribution': 'attribution-positive',
        
        # Fusionner background
        'bg-compare': 'context-background',
        'bg-general': 'context-background',
        'bg-goal': 'context-background',
        'context-background': 'context-background',
        
        # Fusionner causal
        'cause': 'causal-cause',
        'result': 'causal-result',
        
        # Fusionner explanation
        'exp-evidence': 'explanation-evidence',
        'exp-reason': 'explanation-evidence',
        
        # Fusionner manner/means
        'manner-means': 'mode-means',
        'mode-manner': 'mode-means',
        
        # Fusionner evaluation
        'evaluation': 'evaluation-comment',
        
        # Garder tel quel les relations principales
        'adversative-antithesis': 'adversative-antithesis',
        'adversative-concession': 'adversative-concession',
        'attribution-negative': 'attribution-negative',
        'attribution-positive': 'attribution-positive',
        'causal-cause': 'causal-cause',
        'causal-result': 'causal-result',
        'comparison': 'comparison-contrast',
        'contrast': 'comparison-contrast',
        'condition': 'contingency-condition',
        'context-circumstance': 'context-circumstance',
        'contingency-condition': 'contingency-condition',
        'elaboration-additional': 'elaboration-additional',
        'enablement': 'purpose-goal',
        'evaluation-comment': 'evaluation-comment',
        'explanation-evidence': 'explanation-evidence',
        'explanation-justify': 'explanation-justify',
        'explanation-motivation': 'explanation-motivation',
        'joint': 'joint',
        'mode-means': 'mode-means',
        'organization-heading': 'organization-preparation',
        'organization-phatic': 'organization-phatic',
        'organization-preparation': 'organization-preparation',
        'progression': 'temporal-sequence',
        'purpose-attribute': 'purpose-goal',
        'purpose-goal': 'purpose-goal',
        'restatement-partial': 'restatement-partial',
        'same-unit': 'joint',
        'summary': 'restatement-partial',
        'temporal': 'temporal-sequence',
        'topic-question': 'topic-question',
        'topic-solutionhood': 'purpose-goal',
    }
}

# ============================================================================
# CHARGEMENT
# ============================================================================

print("\n📚 Chargement du corpus...")
with open(CONFIG['INPUT_FILE'], 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"   ✓ {len(data):,} relations chargées")

original_relations = Counter([item['relation'] for item in data])
print(f"   ✓ {len(original_relations)} relations uniques")

# ============================================================================
# ÉTAPE 1 : FUSIONNER RELATIONS SIMILAIRES
# ============================================================================

print("\n🔀 ÉTAPE 1 : Fusion des relations similaires...")

merged_data = []
merge_stats = Counter()

for item in data:
    original_rel = item['relation']
    
    # Chercher mapping
    if original_rel in CONFIG['MERGE_RELATIONS']:
        new_rel = CONFIG['MERGE_RELATIONS'][original_rel]
        
        if original_rel != new_rel:
            merge_stats[f"{original_rel} → {new_rel}"] += 1
        
        # Créer nouveau item
        merged_item = item.copy()
        merged_item['relation'] = new_rel
        merged_item['relation_original'] = original_rel
        merged_data.append(merged_item)
    else:
        # Relation non mappée, ignorer
        print(f"   ⚠️  Relation non mappée ignorée : {original_rel}")

print(f"   ✓ {len(merged_data):,} relations après fusion")

if merge_stats:
    print(f"\n   📊 Fusions effectuées :")
    for fusion, count in merge_stats.most_common(10):
        print(f"      • {fusion}: {count:,}")

# Compter après fusion
after_merge_counts = Counter([item['relation'] for item in merged_data])
print(f"   ✓ {len(after_merge_counts)} relations uniques (avant: {len(original_relations)})")

# ============================================================================
# ÉTAPE 2 : FILTRER RELATIONS RARES
# ============================================================================

print(f"\n🔍 ÉTAPE 2 : Filtrage des relations rares (< {CONFIG['MIN_EXAMPLES']} exemples)...")

keep_relations = {rel for rel, count in after_merge_counts.items() 
                  if count >= CONFIG['MIN_EXAMPLES']}

removed_relations = set(after_merge_counts.keys()) - keep_relations

if removed_relations:
    print(f"   ⚠️  Relations supprimées :")
    for rel in sorted(removed_relations):
        print(f"      • {rel:35s}: {after_merge_counts[rel]:3d} exemples")

filtered_data = [item for item in merged_data if item['relation'] in keep_relations]

print(f"   ✓ {len(filtered_data):,} relations gardées")
print(f"   ✓ {len(keep_relations)} relations uniques finales")

# ============================================================================
# STATISTIQUES FINALES
# ============================================================================

print("\n" + "="*70)
print("  📊 RÉSUMÉ DES TRANSFORMATIONS")
print("="*70)

final_counts = Counter([item['relation'] for item in filtered_data])

print(f"\n📈 AVANT → APRÈS :")
print(f"   Relations : {len(original_relations)} → {len(final_counts)}")
print(f"   Exemples  : {len(data):,} → {len(filtered_data):,}")
print(f"   Perte     : {len(data) - len(filtered_data):,} ({((len(data) - len(filtered_data))/len(data)*100):.1f}%)")

print(f"\n🏆 RELATIONS FINALES (Top 20) :")
for i, (rel, count) in enumerate(final_counts.most_common(20), 1):
    pct = (count / len(filtered_data)) * 100
    bar = "█" * int(pct / 2)
    print(f"{i:2d}. {rel:35s}: {count:5,} ({pct:5.1f}%) {bar}")

# ============================================================================
# SAUVEGARDE
# ============================================================================

print(f"\n💾 Sauvegarde du corpus nettoyé...")

with open(CONFIG['OUTPUT_FILE'], 'w', encoding='utf-8') as f:
    json.dump(filtered_data, f, indent=2, ensure_ascii=False)

print(f"   ✅ Corpus nettoyé : {CONFIG['OUTPUT_FILE']}")

# Sauvegarder mapping
mapping_file = CONFIG['OUTPUT_FILE'].replace('.json', '_mapping.json')
mapping_info = {
    'merge_mapping': CONFIG['MERGE_RELATIONS'],
    'original_relations': len(original_relations),
    'final_relations': len(final_counts),
    'original_examples': len(data),
    'final_examples': len(filtered_data),
    'relation_distribution': dict(final_counts)
}

with open(mapping_file, 'w', encoding='utf-8') as f:
    json.dump(mapping_info, f, indent=2)

print(f"   ✅ Mapping sauvegardé : {mapping_file}")

# ============================================================================
# PROCHAINES ÉTAPES
# ============================================================================

print("\n" + "="*70)
print("  🚀 PROCHAINES ÉTAPES")
print("="*70)

print(f"""
1️⃣  Modifier fine_tune_bert_fused.py ligne ~55 :
   'DATA_FILE': '{CONFIG['OUTPUT_FILE']}',

2️⃣  Réentraîner le modèle :
   python fine_tune_bert_fused.py

3️⃣  Performance attendue :
   • Accuracy : 74-76% (au lieu de 67.94%)
   • F1-Weighted : 0.73-0.75 (au lieu de 0.66)
   • Relations : {len(final_counts)} (au lieu de {len(original_relations)})

4️⃣  Si encore < 72.92%, essayer GUM seul :
   GUM est peut-être optimal pour votre cas d'usage
""")

print("="*70)