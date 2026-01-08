import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import json
import os
import pickle

class BERTEmotionClassifier:
    def __init__(self, model_name='bert-base-uncased', num_labels=5):
        self.model_name = model_name
        self.num_labels = num_labels
        self.tokenizer = None
        self.model = None
        self.emotion_labels = ['Bored', 'Confident', 'Confused', 'Curious', 'Frustrated']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.id2label = {0: 'Bored', 1: 'Confident', 2: 'Confused', 3: 'Curious', 4: 'Frustrated'}
        
    def load_model(self, model_path='models/bert_emotion_model_final'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        
        # Load label mappings if available
        label_path = os.path.join(model_path, 'label_mappings.pkl')
        if os.path.exists(label_path):
            with open(label_path, 'rb') as f:
                mappings = pickle.load(f)
                if 'id2label' in mappings:
                    self.id2label = mappings['id2label']
                    self.emotion_labels = [mappings['id2label'][i] for i in range(len(mappings['id2label']))]
    
    def predict(self, text):
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            
            # Enhanced class weights with confidence keywords boost
            class_weights = np.array([1.2, 1.8, 0.6, 1.0, 1.4])  # Bored, Confident, Confused, Curious, Frustrated
            
            # Keyword-based adjustments
            text_lower = text.lower()
            confidence_keywords = ['comfortable', 'confident', 'easy', 'clear', 'understand', 'got it', 'makes sense']
            confusion_keywords = ['confused', 'unclear', 'lost', "don't understand", 'puzzled']
            
            # Boost confidence if confidence keywords found
            if any(keyword in text_lower for keyword in confidence_keywords):
                class_weights[1] *= 2.5  # Boost Confident
                class_weights[2] *= 0.3  # Reduce Confused
            
            # Only boost confusion if explicit confusion keywords found
            elif any(keyword in text_lower for keyword in confusion_keywords):
                class_weights[2] *= 2.0  # Boost Confused
            
            weighted_probs = probs * class_weights
            pred_id = np.argmax(weighted_probs)
            
            emotion = self.id2label[pred_id]
        
        return {
            "emotion": emotion,
            "confidence": float(weighted_probs[pred_id] / np.sum(weighted_probs)),
            "scores": {self.id2label[i]: float(weighted_probs[i] / np.sum(weighted_probs)) for i in range(5)},
            "cleaned_text": text.strip()
        }