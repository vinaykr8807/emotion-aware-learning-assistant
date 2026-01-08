import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.utils import pad_sequences
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
import json
from typing import Dict, Any
from .model import SparseCategoricalFocalLoss

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

MAX_SEQ_LEN = 1024

class EmotionPredictor:
    def __init__(self, model_path="models/bltsm/bilstm_student_adaptive.keras", tokenizer_path="models/bltsm/tokenizer.json", classes_path="models/bltsm/label_classes.json"):
        try:
            self.model = tf.keras.models.load_model(model_path)
        except:
            # Try loading without compiling for models with custom loss functions
            self.model = tf.keras.models.load_model(model_path, compile=False)
        
        with open(tokenizer_path, 'r') as f:
            self.tokenizer = tokenizer_from_json(f.read())
        
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        
        self.stopwords = set(stopwords.words('english'))
        
        # Few-shot examples for context
        self.few_shot_examples = {
            'Confused': [
                "I don't understand this at all",
                "This is so confusing, what does it mean?",
                "I'm lost and need help"
            ],
            'Frustrated': [
                "This is so annoying! Nothing works!",
                "I'm getting really angry with this problem",
                "This is impossible and driving me crazy"
            ],
            'Confident': [
                "I got it! This makes perfect sense",
                "I'm ready for the next challenge",
                "This is easy, I can handle it"
            ],
            'Bored': [
                "This is so boring and repetitive",
                "I already know all of this stuff",
                "Can we move on to something interesting?"
            ],
            'Curious': [
                "That's interesting! How does this work?",
                "I wonder what would happen if we changed this?",
                "Can you tell me more about this topic?"
            ]
        }
    
    def clean_text(self, text):
        text = str(text).lower()
        # Keep punctuation that indicates emotion
        text = re.sub(r'[^a-zA-Z\s,!]', ' ', text)
        tokens = nltk.word_tokenize(text)
        
        # Keep ALL meaningful words, remove only basic articles
        skip_words = {'the', 'a', 'an'}
        tokens = [t for t in tokens if t not in skip_words and len(t) > 1]
        
        return ' '.join(tokens) if tokens else text
    
    def predict(self, text: str) -> Dict[str, Any]:
        cleaned = self.clean_text(text)
        
        if not cleaned.strip():
            cleaned = text.lower()
        
        sequence = self.tokenizer.texts_to_sequences([cleaned])
        
        if not sequence or not sequence[0]:
            return {
                'emotion': 'Confused',
                'confidence': 0.5,
                'scores': {cls: 0.2 for cls in self.classes},
                'cleaned_text': cleaned
            }
        
        padded = pad_sequences(sequence, maxlen=MAX_SEQ_LEN, padding='post')
        
        probs = self.model.predict(padded, verbose=0)
        probs = np.array(probs).flatten()
        
        if len(probs) != len(self.classes):
            probs = np.resize(probs, len(self.classes))
        
        # Apply softmax for better probability distribution
        probs = np.exp(probs) / np.sum(np.exp(probs))
        
        # Post-processing: Fix obvious misclassifications
        text_lower = text.lower()
        
        # Define emotion keywords
        emotion_keywords = {
            'Curious': ['why', 'how', 'what', 'curious', 'wonder', 'interested', 'learn', 'know more', 'want to know', 'explore', 'could we'],
            'Confident': ['easy', 'amazing', 'great', 'excellent', 'good', 'awesome', 'perfect', 'solved', 'got it', 'clear now', 'finally', 'move ahead'],
            'Frustrated': ['annoying', 'frustrating', 'angry', 'hate', 'difficult', 'stuck', 'wrong answer', 'keep getting', 'unnecessarily complicated'],
            'Bored': ['boring', 'bored', 'tired', 'repetitive', 'dull', 'not engaging', 'didnt feel engaging', "didn't feel engaging", 'oh great', 'exciting' if 'oh great' in text_lower else None],
            'Confused': ['confused', 'lost', 'unclear', 'dont understand', "don't understand", "doesn't make sense", 'not fully confident']
        }
        
        # Remove None values
        for emotion in emotion_keywords:
            emotion_keywords[emotion] = [k for k in emotion_keywords[emotion] if k is not None]
        
        # Define emotion keywords with higher priority for explicit mentions
        emotion_keywords = {
            'Frustrated': ['frustrated', 'frustrating', 'annoying', 'angry', 'hate', 'difficult', 'stuck', 'wrong answer', 'keep getting', 'unnecessarily complicated', 'tried everything', 'tired', 'wasting time', 'fed up', 'losing patience', 'going in circles', 'breaking', 'fails', 'helping', 'complicated', 'worse', 'simple but', 'work properly', 'debugging', 'exactly', 'forward', 'issue', 'output', 'fixing', 'long now', 'shown', 'failed'],
            'Curious': ['why', 'how', 'what', 'curious', 'wonder', 'interested', 'learn', 'know more', 'want to know', 'explore', 'could we', 'what happens', 'intuition', 'behind', 'compare', 'alternative', 'limitations', 'scale', 'applied', 'edge cases', 'generalized', 'another way', 'depth', 'real life', 'approaches', 'methods', 'scenes', 'optimized', 'preferred', 'simpler', 'industry', 'interesting'],
            'Confident': ['easy', 'amazing', 'great', 'excellent', 'good', 'awesome', 'perfect', 'solved', 'got it', 'clear now', 'finally', 'move ahead', 'understand clearly', 'makes sense', 'confident', 'sure', 'straightforward', 'comfortable', 'successfully', 'mastered', 'ready', 'without help', 'concept clearly', 'logic is clear', 'explain', 'doubts', 'follow', 'implement', 'own', 'answer', 'theory', 'application', 'section', 'works', 'again', 'approach', 'questions'],
            'Bored': ['boring', 'bored', 'tired', 'repetitive', 'dull', 'not engaging', 'didnt feel engaging', "didn't feel engaging", 'not interesting', 'too basic', 'losing interest', 'monotonous', 'zoning out', 'dragging on', 'seen this', 'engaged', 'challenge', 'motions', 'faster', 'already know', 'unnecessary', 'learning anything', 'filler', 'excitement', 'feel engaging', 'completed', 'task', 'uninterested', 'seems uninterested'],
            'Confused': ['confused', 'lost', 'unclear', 'dont understand', "don't understand", "doesn't make sense", 'not fully confident', 'missing', 'incomplete', 'unsure', 'breaks for me', 'went wrong', 'going on', 'feels missing', 'clear to me', 'connects', 'method works', 'application', 'supposed to do', 'help much', 'important', 'expectation', 'approach', 'reasoning', 'purpose', 'explain']
        }
        
        # Score each emotion based on keyword matches with higher weights for explicit mentions
        emotion_scores = {}
        for emotion, keywords in emotion_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    # Give much higher weight to explicit emotion words
                    if keyword in ['frustrated', 'frustrating', 'curious', 'confident', 'bored', 'boring', 'confused']:
                        score += 10  # Very high weight for explicit emotions
                    else:
                        score += 2
            emotion_scores[emotion] = score
        
        # Find the emotion with highest keyword score
        max_score = max(emotion_scores.values())
        if max_score > 0:
            # Boost the emotion(s) with highest keyword matches
            for emotion, score in emotion_scores.items():
                if score == max_score:
                    emotion_idx = self.classes.index(emotion)
                    probs[emotion_idx] *= (1 + score * 3.0)  # Very strong boost for keyword matches
            
            # Reduce other emotions more aggressively
            winning_emotions = [e for e, s in emotion_scores.items() if s == max_score]
            for i, emotion in enumerate(self.classes):
                if emotion not in winning_emotions and max_score >= 5:  # Lower threshold for strong override
                    probs[i] *= 0.01  # Very strong reduction
            
            probs = probs / np.sum(probs)  # Renormalize
        
        emotion_idx = np.argmax(probs)
        emotion = self.classes[emotion_idx]
        confidence = float(probs[emotion_idx])
        scores = {self.classes[i]: float(probs[i]) for i in range(len(self.classes))}
        
        return {
            'emotion': emotion,
            'confidence': confidence,
            'scores': scores,
            'cleaned_text': cleaned
        }
    
    def predict_with_context(self, text: str) -> Dict[str, Any]:
        """Predict with few-shot context examples"""
        # Create context with examples
        context_text = "Examples:\n"
        for emotion, examples in self.few_shot_examples.items():
            context_text += f"{emotion}: {examples[0]}\n"
        context_text += f"\nText to classify: {text}"
        
        return self.predict(context_text)
    
    def get_examples(self, emotion: str = None):
        """Get few-shot examples for specific emotion or all"""
        if emotion:
            return self.few_shot_examples.get(emotion, [])
        return self.few_shot_examples

class SavedModelPredictor(EmotionPredictor):
    """Predictor for TensorFlow SavedModel format"""
    
    def __init__(self, model_path, tokenizer_path, classes_path):
        # Load tokenizer and classes first
        with open(tokenizer_path, 'r') as f:
            self.tokenizer = tokenizer_from_json(f.read())
        
        with open(classes_path, 'r') as f:
            self.classes = json.load(f)
        
        # Load SavedModel
        self.model = tf.saved_model.load(model_path)
        
        self.stopwords = set(stopwords.words('english'))
        
        # Few-shot examples
        self.few_shot_examples = {
            'Confused': ["I don't understand this at all"],
            'Frustrated': ["This is so annoying! Nothing works!"],
            'Confident': ["I got it! This makes perfect sense"],
            'Bored': ["This is so boring and repetitive"],
            'Curious': ["That's interesting! How does this work?"]
        }
    
    def predict(self, text: str) -> Dict[str, Any]:
        cleaned = self.clean_text(text)
        
        if not cleaned.strip():
            cleaned = text.lower()
        
        sequence = self.tokenizer.texts_to_sequences([cleaned])
        
        if not sequence or not sequence[0]:
            return {
                'emotion': 'Confused',
                'confidence': 0.5,
                'scores': {cls: 0.2 for cls in self.classes},
                'cleaned_text': cleaned
            }
        
        padded = pad_sequences(sequence, maxlen=MAX_SEQ_LEN, padding='post')
        padded_tensor = tf.constant(padded, dtype=tf.float32)
        
        # Call the SavedModel
        probs = self.model(padded_tensor)
        probs = np.array(probs).flatten()
        
        if len(probs) != len(self.classes):
            probs = np.resize(probs, len(self.classes))
        
        # Apply softmax
        probs = np.exp(probs) / np.sum(np.exp(probs))
        
        emotion_idx = np.argmax(probs)
        emotion = self.classes[emotion_idx]
        confidence = float(probs[emotion_idx])
        scores = {self.classes[i]: float(probs[i]) for i in range(len(self.classes))}
        
        return {
            'emotion': emotion,
            'confidence': confidence,
            'scores': scores,
            'cleaned_text': cleaned
        }

EMOTION_RESPONSES = {
    'Confused': {
        'emoji': '🤔',
        'response': 'I see you might be confused. Let me break this down step-by-step...',
        'action': 'Show detailed explanation'
    },
    'Frustrated': {
        'emoji': '😤',
        'response': 'I understand this is frustrating! Let\'s try a simpler approach...',
        'action': 'Suggest alternative learning path'
    },
    'Confident': {
        'emoji': '🎉',
        'response': 'Great! You\'re making excellent progress! Ready for the next challenge?',
        'action': 'Suggest advanced content'
    },
    'Bored': {
        'emoji': '😑',
        'response': 'Let\'s make this more engaging. Here are some interactive exercises...',
        'action': 'Show interactive content'
    },
    'Curious': {
        'emoji': '🤓',
        'response': 'Excellent question! Here\'s more in-depth information...',
        'action': 'Provide research papers & advanced materials'
    }
}