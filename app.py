import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
from src.preprocessing import EmotionPredictor, EMOTION_RESPONSES
from src.bert_model import BERTEmotionClassifier
import google.generativeai as genai
import random
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

st.set_page_config(page_title="AI Learning Assistant", page_icon="🤖", layout="wide")

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model_gemini = genai.GenerativeModel('gemini-2.5-flash')

# Initialize session state
if 'emotion_history' not in st.session_state:
    st.session_state.emotion_history = []

@st.cache_resource
def load_models():
    try:
        bilstm_model = EmotionPredictor("models/bltsm/bilstm_student_adaptive.keras")
        
        # Load BERT model if available
        bert_model = None
        try:
            bert_model = BERTEmotionClassifier()
            bert_model.load_model('models/bert_emotion_model_final')
        except:
            pass
        
        return bilstm_model, bert_model, "✅ Models loaded"
    except Exception as e:
        return None, None, f"❌ Error: {e}"

@st.cache_data
def load_csv_responses():
    try:
        examples_df = pd.read_csv("emotion_response_examples.csv")
        mapping_df = pd.read_csv("emotion_response_mapping.csv")
        return examples_df, mapping_df
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame()
    """Predict emotion using saved CSV data with similarity matching"""
    if examples_df.empty:
        return None
    
    from difflib import SequenceMatcher
    
    # Find most similar text in CSV
    similarities = []
    for _, row in examples_df.iterrows():
        similarity = SequenceMatcher(None, text.lower(), str(row['text']).lower()).ratio()
        similarities.append((similarity, row['emotion'], row['confidence'], row['response']))
    
    # Get best match
    best_match = max(similarities, key=lambda x: x[0])
    similarity_score, emotion, confidence, response = best_match
    
    # Only use CSV prediction if similarity is high enough
    if similarity_score > 0.6:
        # Create emotion scores (simplified)
        emotions = ['Bored', 'Confident', 'Confused', 'Curious', 'Frustrated']
        scores = {em: 0.1 for em in emotions}
        scores[emotion.title()] = confidence
        
        return {
            'emotion': emotion.title(),
            'confidence': confidence,
            'scores': scores,
            'cleaned_text': text,
            'similarity': similarity_score,
            'csv_response': response
        }
    
    return None

def get_gemini_response(field, problem, emotion, confidence):
    """Get AI response from Gemini based on field and problem."""
    try:
        prompt = f"""
        You are a helpful learning assistant. A student studying {field} is feeling {emotion} (confidence: {confidence:.1%}) about this problem:
        
        "{problem}"
        
        Provide a clear, supportive response with:
        1. Brief acknowledgment of their feeling
        2. One specific tip or strategy for {field}
        3. One encouraging next step
        
        Use simple, clear language. Keep each point to 1-2 sentences. No markdown formatting.
        """
        
        response = model_gemini.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"AI response unavailable: {e}"

def save_to_csv(field, problem, emotion, confidence, ai_response):
    """Save new interaction to CSV files."""
    try:
        # Update examples CSV
        new_example = {
            'text': problem,
            'emotion': emotion.lower(),
            'confidence': confidence,
            'response': ai_response,
            'field': field,
            'timestamp': datetime.now().isoformat()
        }
        
        # Check if file exists
        if os.path.exists("emotion_response_examples.csv"):
            df = pd.read_csv("emotion_response_examples.csv")
            df = pd.concat([df, pd.DataFrame([new_example])], ignore_index=True)
        else:
            df = pd.DataFrame([new_example])
        
        df.to_csv("emotion_response_examples.csv", index=False)
        
        # Update mapping CSV if new emotion-response pair
        if os.path.exists("emotion_response_mapping.csv"):
            mapping_df = pd.read_csv("emotion_response_mapping.csv")
            if emotion not in mapping_df['emotion'].values:
                new_mapping = pd.DataFrame([{'emotion': emotion, 'response': ai_response}])
                mapping_df = pd.concat([mapping_df, new_mapping], ignore_index=True)
                mapping_df.to_csv("emotion_response_mapping.csv", index=False)
        
        return True
    except Exception as e:
        st.error(f"Failed to save to CSV: {e}")
        return False

def add_to_history(field, problem, emotion, confidence, ai_response, bilstm_scores, bert_result=None):
    # Detect mixed emotions for history
    def get_mixed_emotions(scores, threshold=0.15):
        sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = sorted_emotions[0]
        mixed = [primary]
        
        for emotion_name, score in sorted_emotions[1:]:
            if score >= threshold:
                mixed.append((emotion_name, score))
        
        return mixed if len(mixed) > 1 else [primary]
    
    mixed_emotions = get_mixed_emotions(bilstm_scores)
    emotion_label = " + ".join([em[0] for em in mixed_emotions]) if len(mixed_emotions) > 1 else emotion
    
    # Add BiLSTM entry
    st.session_state.emotion_history.append({
        'timestamp': datetime.now(),
        'field': field,
        'problem': problem,
        'emotion': emotion_label,
        'confidence': confidence,
        'ai_response': ai_response,
        'all_scores': bilstm_scores,
        'model': 'BiLSTM'
    })
    
    # Add BERT entry if available
    if bert_result:
        bert_mixed = get_mixed_emotions(bert_result['scores'])
        bert_emotion_label = " + ".join([em[0] for em in bert_mixed]) if len(bert_mixed) > 1 else bert_result['emotion']
        
        st.session_state.emotion_history.append({
            'timestamp': datetime.now(),
            'field': field,
            'problem': problem,
            'emotion': bert_emotion_label,
            'confidence': bert_result['confidence'],
            'ai_response': ai_response,
            'all_scores': bert_result['scores'],
            'model': 'BERT'
        })

def main():
    st.title("🤖 AI-Powered Learning Assistant")
    st.write("Get personalized help based on your field and emotional state")
    
    bilstm_model, bert_model, status = load_models()
    examples_df, mapping_df = load_csv_responses()
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Dashboard")
        st.write(f"Models: {status}")
        st.write(f"Total Interactions: {len(st.session_state.emotion_history)}")
        st.write(f"CSV Examples: {len(examples_df)}")
        
        if st.button("Clear History"):
            st.session_state.emotion_history = []
            st.rerun()
        
        # Recent interactions
        if st.session_state.emotion_history:
            st.subheader("Recent Sessions")
            recent = st.session_state.emotion_history[-3:]
            for item in reversed(recent):
                st.write(f"• {item['field']}: {item['emotion']} ({item['confidence']:.1%})")
    
    if not bilstm_model:
        st.error("Models not available")
        return
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📚 Tell us about your learning challenge")
        
        # Field selection
        field = st.selectbox(
            "What field are you studying?",
            ["Computer Science", "Mathematics", "Physics", "Chemistry", "Biology", 
             "Engineering", "Business", "Literature", "History", "Psychology", "Other"],
            help="Select your area of study for personalized responses"
        )
        
        # Problem description
        problem = st.text_area(
            f"Describe your {field} problem or challenge:",
            placeholder=f"e.g., 'I'm struggling with algorithms in {field}' or 'This concept is confusing'",
            height=120
        )
        
        # Quick examples based on field
        st.write("**Quick Examples:**")
        examples = {
            "Computer Science": ["I'm confused about recursion", "Debugging is frustrating", "I'm curious about machine learning"],
            "Mathematics": ["Calculus is too difficult", "I'm confident with algebra", "Statistics is boring"],
            "Physics": ["Quantum mechanics confuses me", "I love thermodynamics", "Optics is challenging"]
        }
        
        if field in examples:
            example_col1, example_col2, example_col3 = st.columns(3)
            for i, example in enumerate(examples[field][:3]):
                with [example_col1, example_col2, example_col3][i]:
                    if st.button(example, key=f"example_{i}"):
                        problem = example
    
    with col2:
        st.subheader("⚙️ Settings")
        use_ai = st.checkbox("Use AI Response (Gemini)", value=True)
        save_data = st.checkbox("Save to CSV for learning", value=True)
        show_details = st.checkbox("Show analysis details", value=False)
        
        # CSV Prediction Option
        st.markdown("---")
        st.write("**📊 Predict from Saved Data**")
        use_csv_prediction = st.checkbox("Use CSV-based prediction", value=False)
        
        if use_csv_prediction and len(examples_df) > 0:
            st.info(f"Using {len(examples_df)} saved examples for prediction")
    
    # Analysis button
    if st.button("🔍 Get AI Learning Help", type="primary", use_container_width=True):
        if problem.strip():
            with st.spinner("Analyzing your learning state..."):
                # Get predictions from models
                bilstm_result = bilstm_model.predict(problem)
                bert_result = bert_model.predict(problem) if bert_model else None
                
                # Use BiLSTM result for AI response (or you can choose based on confidence)
                emotion_result = bilstm_result
                emotion = emotion_result['emotion']
                confidence = emotion_result['confidence']
                
                # Get AI response
                if use_ai:
                    ai_response = get_gemini_response(field, problem, emotion, confidence)
                else:
                    ai_response = EMOTION_RESPONSES[emotion]['response']
                
                # Save to CSV
                if save_data:
                    save_success = save_to_csv(field, problem, emotion, confidence, ai_response)
                    if save_success:
                        st.success("💾 Interaction saved to improve future responses!")
                
                # Add to session history
                add_to_history(field, problem, emotion, confidence, ai_response, bilstm_result['scores'], bert_result)
                
                # Display results
                st.markdown("---")
                
                # Model comparison with mixed sentiment detection
                st.subheader("🔬 Model Predictions Comparison")
                if bert_result:
                    col1, col2 = st.columns(2)
                else:
                    col1 = st.columns(1)[0]
                
                # Function to detect mixed sentiment
                def get_mixed_emotions(scores, threshold=0.15):
                    sorted_emotions = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                    primary = sorted_emotions[0]
                    mixed = [primary]
                    
                    for emotion, score in sorted_emotions[1:]:
                        if score >= threshold:
                            mixed.append((emotion, score))
                    
                    return mixed if len(mixed) > 1 else [primary]
                
                with col1:
                    st.write("**BiLSTM Student Adaptive**")
                    bilstm_mixed = get_mixed_emotions(bilstm_result['scores'])
                    
                    if len(bilstm_mixed) > 1:
                        # Mixed sentiment display
                        mixed_text = " + ".join([f"{EMOTION_RESPONSES[em[0]]['emoji']} {em[0]}" for em in bilstm_mixed])
                        st.metric("Mixed Emotions", mixed_text, f"Primary: {bilstm_mixed[0][1]:.1%}")
                    else:
                        # Single emotion display
                        bilstm_emoji = EMOTION_RESPONSES[bilstm_result['emotion']]['emoji']
                        st.metric("Emotion", f"{bilstm_emoji} {bilstm_result['emotion']}", f"{bilstm_result['confidence']:.1%}")
                    
                    for emotion_name, score in sorted(bilstm_result['scores'].items(), key=lambda x: x[1], reverse=True):
                        st.progress(score, text=f"{emotion_name}: {score:.1%}")
                
                if bert_result:
                    with col2:
                        st.write("**BERT Transformer**")
                        bert_mixed = get_mixed_emotions(bert_result['scores'])
                        
                        if len(bert_mixed) > 1:
                            mixed_text = " + ".join([f"{EMOTION_RESPONSES[em[0]]['emoji']} {em[0]}" for em in bert_mixed])
                            st.metric("Mixed Emotions", mixed_text, f"Primary: {bert_mixed[0][1]:.1%}")
                        else:
                            bert_emoji = EMOTION_RESPONSES[bert_result['emotion']]['emoji']
                            st.metric("Emotion", f"{bert_emoji} {bert_result['emotion']}", f"{bert_result['confidence']:.1%}")
                        
                        for emotion_name, score in sorted(bert_result['scores'].items(), key=lambda x: x[1], reverse=True):
                            st.progress(score, text=f"{emotion_name}: {score:.1%}")
                
                # AI Response
                st.subheader("🤖 AI Learning Assistant Response")
                
                # Clean and format the AI response
                clean_response = ai_response.strip().replace('\n\n', '\n').replace('**', '')
                
                # Show which model was used for response
                st.info(f"💡 **AI Response based on BiLSTM prediction: {bilstm_result['emotion']}**")
                st.write(clean_response)
                
                # Add helpful formatting if response contains numbered points
                if any(char.isdigit() and char in '123456789' for char in clean_response[:50]):
                    st.caption("📝 Follow these steps for better learning outcomes")
                
                # Additional resources
                st.subheader("📖 Additional Support")
                st.info(f"**Strategy:** {EMOTION_RESPONSES[emotion]['action']}")
                
                # Analysis details
                if show_details:
                    with st.expander("🔍 Analysis Details"):
                        st.write(f"**Original Problem:** {problem}")
                        st.write(f"**BiLSTM Processed:** {bilstm_result['cleaned_text']}")
                        st.write(f"**BiLSTM Confidence:** {bilstm_result['confidence']:.3f}")
                        st.write(f"**AI Model:** Gemini 2.5 Flash")
                        st.write(f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            st.warning("Please describe your learning challenge.")
    
    # Analytics Dashboard
    if st.session_state.emotion_history:
        st.markdown("---")
        st.header("📈 Learning Analytics")
        
        df = pd.DataFrame(st.session_state.emotion_history)
        
        tab1, tab2, tab3 = st.tabs(["Emotions", "Fields", "Summary"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                emotion_counts = df['emotion'].value_counts()
                fig1 = px.pie(values=emotion_counts.values, names=emotion_counts.index, 
                             title="Emotion Distribution")
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                df_copy = df.copy()
                df_copy['time'] = df_copy['timestamp'].dt.strftime('%H:%M:%S')
                fig2 = px.line(df_copy, x='time', y='confidence', color='emotion', 
                              title="Emotional Journey", markers=True)
                st.plotly_chart(fig2, use_container_width=True)
        
        with tab2:
            if 'model' in df.columns:
                field_emotion = df.groupby(['field', 'emotion', 'model']).size().reset_index(name='count')
                fig3 = px.bar(field_emotion, x='field', y='count', color='emotion', facet_col='model',
                             title="Emotions by Study Field & Model")
            else:
                field_emotion = df.groupby(['field', 'emotion']).size().reset_index(name='count')
                fig3 = px.bar(field_emotion, x='field', y='count', color='emotion',
                             title="Emotions by Study Field")
            st.plotly_chart(fig3, use_container_width=True)
        
        with tab3:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Sessions", len(df))
            with col2:
                st.metric("Avg Confidence", f"{df['confidence'].mean():.1%}")
            with col3:
                st.metric("Most Common Field", df['field'].mode().iloc[0] if not df.empty else 'N/A')
            with col4:
                st.metric("Dominant Emotion", df['emotion'].mode().iloc[0] if not df.empty else 'N/A')
            
            # Recent interactions table
            st.subheader("Recent Learning Sessions")
            recent_df = df.tail(5)[['timestamp', 'field', 'emotion', 'confidence']].copy()
            recent_df['timestamp'] = recent_df['timestamp'].dt.strftime('%H:%M:%S')
            st.dataframe(recent_df, use_container_width=True)

if __name__ == "__main__":
    main()