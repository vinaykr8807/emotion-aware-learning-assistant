from emotion_predictor import EmotionPredictor

model = EmotionPredictor()

hard_few_shot_tests = [
    {
        "text": "I followed all the steps exactly, yet the output still doesn't make sense.",
        "expected": "Confused",
        "challenge": "Confusion without explicit words like 'confused'"
    },
    {
        "text": "I keep getting the same wrong answer, but I guess that's part of learning.",
        "expected": "Frustrated",
        "challenge": "Frustration masked by politeness"
    },
    {
        "text": "Oh great, another formula to memorize. This is exciting.",
        "expected": "Bored",
        "challenge": "Sarcasm"
    },
    {
        "text": "I think I understand the idea, but I'm not fully confident yet.",
        "expected": "Confused",
        "challenge": "Mixed emotions"
    },
    {
        "text": "The concept is clear now, I can finally move ahead.",
        "expected": "Confident",
        "challenge": "Subtle confidence"
    },
    {
        "text": "This topic is simple, but the explanation made it unnecessarily complicated.",
        "expected": "Frustrated",
        "challenge": "Blame directed at material, not self"
    },
    {
        "text": "Could we explore why this approach works instead of just applying it?",
        "expected": "Curious",
        "challenge": "Curiosity framed academically"
    },
    {
        "text": "I completed the task, but it didn't feel engaging at all.",
        "expected": "Bored",
        "challenge": "Emotion expressed indirectly"
    },
    {
        "text": "This is way too easy for me, I need something harder.",
        "expected": "Bored",
        "challenge": "Boredom from lack of challenge"
    },
    {
        "text": "I'm getting nowhere with this problem no matter what I try.",
        "expected": "Frustrated",
        "challenge": "Frustration without anger words"
    },
    {
        "text": "Wait, I think I see the pattern now!",
        "expected": "Confident",
        "challenge": "Sudden realization confidence"
    },
    {
        "text": "What would happen if we changed the initial conditions?",
        "expected": "Curious",
        "challenge": "Hypothetical curiosity"
    },
    {
        "text": "The instructions seem incomplete or missing something.",
        "expected": "Confused",
        "challenge": "Confusion about missing information"
    },
    {
        "text": "I've been working on this for hours and still nothing.",
        "expected": "Frustrated",
        "challenge": "Time-based frustration"
    },
    {
        "text": "This looks familiar, I've done similar problems before.",
        "expected": "Confident",
        "challenge": "Experience-based confidence"
    },
    {
        "text": "Same old approach, nothing new to learn here.",
        "expected": "Bored",
        "challenge": "Repetition boredom"
    },
    {
        "text": "I wonder what the real-world applications of this are.",
        "expected": "Curious",
        "challenge": "Application curiosity"
    },
    {
        "text": "Something doesn't add up in this calculation.",
        "expected": "Confused",
        "challenge": "Mathematical confusion"
    },
    {
        "text": "Every time I think I got it, another error pops up.",
        "expected": "Frustrated",
        "challenge": "Recurring failure frustration"
    },
    {
        "text": "Perfect! That's exactly what I expected to see.",
        "expected": "Confident",
        "challenge": "Validation confidence"
    }
]

print("BILSTM STUDENT ADAPTIVE MODEL TEST")
print("=" * 50)

correct = 0
for i, test in enumerate(hard_few_shot_tests, 1):
    result = model.predict(test["text"])
    predicted = result['emotion']
    confidence = result['confidence']
    expected = test["expected"]
    
    is_correct = predicted == expected
    status = "PASS" if is_correct else "FAIL"
    
    print(f"\nTest {i}: {status}")
    print(f"Text: '{test['text']}'")
    print(f"Expected: {expected} | Predicted: {predicted} ({confidence:.1%})")
    print(f"Challenge: {test['challenge']}")
    
    if is_correct:
        correct += 1

accuracy = correct / len(hard_few_shot_tests)
print(f"\n{'='*50}")
print(f"Accuracy: {correct}/{len(hard_few_shot_tests)} ({accuracy:.1%})")