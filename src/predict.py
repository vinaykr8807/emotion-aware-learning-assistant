from preprocessing import EmotionPredictor

def predict_emotion(text, model_path="models/bilstm_student_adaptive.keras"):
    """Simple prediction function"""
    predictor = EmotionPredictor(model_path)
    return predictor.predict(text)

if __name__ == "__main__":
    # Example usage
    text = "I'm confused about this topic"
    result = predict_emotion(text)
    print(f"Text: '{text}'")
    print(f"Emotion: {result['emotion']} (confidence: {result['confidence']:.3f})")