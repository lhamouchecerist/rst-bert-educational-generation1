"""
fine_tune_bert_fused.py
=======================
Réentraîne BERT sur GUM+SciDTB fusionnés (17,027 relations)
VERSION COMPLÈTE ET CORRIGÉE
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizer, 
    BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'DATA_FILE': 'data/gum_scidtb_cleaned.json',
    'OUTPUT_DIR': 'bert_rst_fused_model',
    
    'MODEL_NAME': 'bert-base-uncased',
    'MAX_LENGTH': 128,
    
    'BATCH_SIZE': 16,
    'EPOCHS': 5,
    'LEARNING_RATE': 2e-5,
    'WARMUP_STEPS': 500,
    'WEIGHT_DECAY': 0.01,
    
    'TRAIN_SIZE': 0.8,
    'VAL_SIZE': 0.1,
    'TEST_SIZE': 0.1,
    
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu'
}

print(f"""
{'='*70}
  RÉENTRAÎNEMENT BERT RST - CORPUS FUSIONNÉ GUM+SciDTB
{'='*70}

Configuration :
  • Données     : {CONFIG['DATA_FILE']}
  • Relations   : 17,027 paires
  • Device      : {CONFIG['DEVICE']}
  • Epochs      : {CONFIG['EPOCHS']}
  • Batch size  : {CONFIG['BATCH_SIZE']}

""")

# ============================================================================
# DATASET
# ============================================================================

class RSTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

# ============================================================================
# CHARGEMENT DONNÉES
# ============================================================================

def load_fused_corpus(file_path):
    print(f"📚 Chargement du corpus fusionné...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"   ✓ {len(data):,} relations chargées")
    
    texts = []
    labels = []
    
    for item in data:
        text = f"{item['edu1']} [SEP] {item['edu2']}"
        texts.append(text)
        labels.append(item['relation'])
    
    return texts, labels

# ============================================================================
# ENTRAÎNEMENT
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        logits = outputs.logits
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(true_labels, predictions)
    
    return avg_loss, accuracy

def evaluate(model, dataloader, device):
    model.eval()
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(true_labels, predictions)
    f1_weighted = f1_score(true_labels, predictions, average='weighted')
    f1_macro = f1_score(true_labels, predictions, average='macro')
    
    return predictions, true_labels, accuracy, f1_weighted, f1_macro

# ============================================================================
# MAIN
# ============================================================================

def main():
    # Charger données
    texts, labels = load_fused_corpus(CONFIG['DATA_FILE'])
    
    # Encoder labels
    print("\n🔤 Encodage des relations...")
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    
    num_labels = len(label_encoder.classes_)
    print(f"   ✓ {num_labels} relations uniques détectées")
    
    # Split données
    print("\n📊 Séparation train/val/test...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, encoded_labels,
        test_size=(CONFIG['VAL_SIZE'] + CONFIG['TEST_SIZE']),
        random_state=42,
        stratify=encoded_labels
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=CONFIG['TEST_SIZE']/(CONFIG['VAL_SIZE'] + CONFIG['TEST_SIZE']),
        random_state=42,
        stratify=y_temp
    )
    
    print(f"   ✓ Train: {len(X_train):,}")
    print(f"   ✓ Val:   {len(X_val):,}")
    print(f"   ✓ Test:  {len(X_test):,}")
    
    # Tokenizer
    print("\n🔧 Chargement du tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(CONFIG['MODEL_NAME'])
    
    # Datasets
    train_dataset = RSTDataset(X_train, y_train, tokenizer, CONFIG['MAX_LENGTH'])
    val_dataset = RSTDataset(X_val, y_val, tokenizer, CONFIG['MAX_LENGTH'])
    test_dataset = RSTDataset(X_test, y_test, tokenizer, CONFIG['MAX_LENGTH'])
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['BATCH_SIZE'])
    test_loader = DataLoader(test_dataset, batch_size=CONFIG['BATCH_SIZE'])
    
    # Modèle avec mapping de labels
    print("\n🤖 Chargement du modèle BERT...")
    
    # Créer les mappings id2label et label2id
    id2label = {i: label for i, label in enumerate(label_encoder.classes_)}
    label2id = {label: i for i, label in enumerate(label_encoder.classes_)}
    
    print(f"   ✓ Mappings créés:")
    print(f"      Exemple: {id2label[0]} = ID 0")
    
    model = BertForSequenceClassification.from_pretrained(
        CONFIG['MODEL_NAME'],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )
    model.to(CONFIG['DEVICE'])
    
    # Optimizer & Scheduler
    optimizer = AdamW(model.parameters(), lr=CONFIG['LEARNING_RATE'], weight_decay=CONFIG['WEIGHT_DECAY'])
    total_steps = len(train_loader) * CONFIG['EPOCHS']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=CONFIG['WARMUP_STEPS'],
        num_training_steps=total_steps
    )
    
    print(f"\n{'='*70}")
    print("  🚀 DÉBUT DE L'ENTRAÎNEMENT")
    print(f"{'='*70}\n")
    
    # Entraînement
    best_val_acc = 0
    
    for epoch in range(CONFIG['EPOCHS']):
        print(f"\n📅 Epoch {epoch + 1}/{CONFIG['EPOCHS']}")
        print("-" * 70)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, CONFIG['DEVICE'])
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        
        # Validation
        _, _, val_acc, val_f1_weighted, val_f1_macro = evaluate(model, val_loader, CONFIG['DEVICE'])
        print(f"   Val Acc: {val_acc:.4f} | Val F1-W: {val_f1_weighted:.4f} | Val F1-M: {val_f1_macro:.4f}")
        
        # Sauvegarder meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"   ⭐ Nouveau meilleur modèle ! (Acc: {val_acc:.4f})")
            os.makedirs(CONFIG['OUTPUT_DIR'], exist_ok=True)
            model.save_pretrained(CONFIG['OUTPUT_DIR'])
            tokenizer.save_pretrained(CONFIG['OUTPUT_DIR'])
            
            # Sauvegarder label encoder
            import pickle
            with open(os.path.join(CONFIG['OUTPUT_DIR'], 'label_encoder.pkl'), 'wb') as f:
                pickle.dump(label_encoder, f)
    
    # Test final
    print(f"\n{'='*70}")
    print("  📊 ÉVALUATION FINALE SUR TEST SET")
    print(f"{'='*70}\n")
    
    # Recharger meilleur modèle
    model = BertForSequenceClassification.from_pretrained(CONFIG['OUTPUT_DIR'])
    model.to(CONFIG['DEVICE'])
    
    predictions, true_labels, test_acc, test_f1_weighted, test_f1_macro = evaluate(
        model, test_loader, CONFIG['DEVICE']
    )
    
    print(f"\n🎯 RÉSULTATS FINAUX:")
    print(f"   • Accuracy:        {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"   • F1-Score (W):    {test_f1_weighted:.4f}")
    print(f"   • F1-Score (Macro):{test_f1_macro:.4f}")
    
    # Rapport détaillé
    print(f"\n📋 RAPPORT DÉTAILLÉ PAR RELATION:\n")
    report = classification_report(
        true_labels,
        predictions,
        target_names=label_encoder.classes_,
        digits=4
    )
    print(report)
    
    # Sauvegarder rapport
    with open(os.path.join(CONFIG['OUTPUT_DIR'], 'evaluation_report.txt'), 'w') as f:
        f.write(f"BERT RST - Corpus Fusionné GUM+SciDTB\n")
        f.write(f"{'='*70}\n\n")
        f.write(f"Accuracy: {test_acc:.4f}\n")
        f.write(f"F1-Score (Weighted): {test_f1_weighted:.4f}\n")
        f.write(f"F1-Score (Macro): {test_f1_macro:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    
    print(f"\n✅ Modèle sauvegardé dans: {CONFIG['OUTPUT_DIR']}/")
    print(f"✅ Rapport sauvegardé dans: {CONFIG['OUTPUT_DIR']}/evaluation_report.txt")
    
    print(f"\n{'='*70}")
    print("  🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()