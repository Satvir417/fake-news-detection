import streamlit as st
import pickle
from datetime import datetime
import time  # For animations/simulations
import pandas as pd  # For data handling in history
import plotly.express as px  # For charts in stats
import re  # For URL validation (kept in case you add back later)
import nltk  # Added for text cleaning
from nltk.corpus import stopwords  # Added for text cleaning
from nltk.stem.porter import PorterStemmer  # Added for text cleaning

# Import the URL analysis function from the separate file
from url_analysis import analyze_url

# Download NLTK data (run once)
nltk.download('stopwords')

# Page configuration for branding and layout
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",  # Changed back to "wide" to utilize full screen width for 1920x1080 resolution, allowing better use of space on larger displays
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling (advanced, website-like design with animations and responsiveness)
st.markdown("""
<style>
    /* Global styles */
    body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .main { 
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);  /* Changed to a vibrant purple-blue gradient for a modern look */
        color: #333; 
        padding: 20px;
        min-height: 100vh;
    }
    
    /* Hero section */
    .hero {
        text-align: center;
        padding: 50px 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 20px;
        margin-bottom: 30px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        animation: fadeIn 1s ease-in;
    }
    .hero h1 { font-size: 3em; margin: 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3); }
    .hero p { font-size: 1.2em; margin: 10px 0 0 0; opacity: 0.9; }
    
    /* Cards with hover effects - Changed background to remove white line/tint, now a subtle gradient */
    .card { 
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);  /* Changed from white-ish to light blue gradient */
        border-radius: 10px; 
        padding: 20px; 
        box-shadow: 0 4px 8px rgba(0,0,0,0.1); 
        margin: 20px 0; 
        color: #333;
        transition: transform 0.3s, box-shadow 0.3s;
        border: 1px solid #90caf9;  /* Added subtle border for definition */
    }
    .card:hover { 
        transform: translateY(-5px); 
        box-shadow: 0 8px 16px rgba(0,0,0,0.2); 
    }
    
    /* Buttons - Changed color to blue gradient and shape to less rounded */
    .stButton>button { 
        background: linear-gradient(45deg, #2196F3, #21CBF3);  /* Changed to blue gradient */
        color: white; 
        border-radius: 10px;  /* Changed to less rounded for a different shape */
        border: none; 
        padding: 20px 40px;  /* Even larger padding */
        font-size: 20px;  /* Larger font */
        font-weight: bold;
        transition: all 0.4s ease;  /* Smoother transitions */
        cursor: pointer;
        display: inline-block;  /* Changed to inline-block for side-by-side */
        margin: 10px 10px;  /* Adjusted margin for spacing in row */
        width: auto; 
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);  /* Added shadow for depth */
        text-transform: uppercase;  /* Uppercase for emphasis */
        letter-spacing: 1px;  /* Slight letter spacing */
    }
    .stButton>button:hover { 
        background: linear-gradient(45deg, #21CBF3, #2196F3);  /* Reversed for hover */
        transform: scale(1.15) translateY(-2px);  /* Larger scale and lift */
        box-shadow: 0 8px 16px rgba(0,0,0,0.3), 0 0 20px rgba(33,150,243,0.5);  /* Added blue glow effect */
    }
    .stButton>button:active {
        transform: scale(1.05) translateY(0px);  /* Pressed effect */
        box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    
    /* Text areas and inputs */
    .stTextArea textarea, .stTextInput input { 
        border-radius: 10px; 
        border: 2px solid #2196F3;  /* Updated to match button color */
        padding: 10px;
        transition: border-color 0.3s;
    }
    .stTextArea textarea:focus, .stTextInput input:focus { border-color: #21CBF3; }
    
    /* Alerts */
    .stSuccess, .stWarning, .stInfo, .stError { 
        border-radius: 5px; 
        padding: 10px; 
        margin: 5px 0;
        animation: slideIn 0.5s ease-out;
    }
    
    /* Progress bar */
    .stProgress > div > div { background: linear-gradient(45deg, #2196F3, #21CBF3); }  /* Updated to blue */
    
    /* Footer */
    .footer { 
        text-align: center; 
        margin-top: 30px; 
        color: #666; 
        padding: 15px;
        background: rgba(255,255,255,0.8);
        border-radius: 10px;
    }
    
    /* Animations */
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes slideIn { from { transform: translateX(-100%); } to { transform: translateX(0); } }
    
    /* Responsive design - Enhanced for larger screens like 1920x1080 */
    @media (max-width: 768px) {
        .hero h1 { font-size: 2em; }
        .card { padding: 20px; }
        .stButton>button { 
            width: 100%; 
            margin: 5px 0; 
            display: block;  /* Stack on mobile */
        }  /* On mobile, full width and stacked */
    }
    @media (min-width: 1920px) {
        .hero h1 { font-size: 4em; }  /* Larger font for high-res screens */
        .card { padding: 40px; max-width: 1200px; margin: 20px auto; }  /* Center and limit width for readability */
        .stButton>button { font-size: 24px; padding: 25px 50px; }  /* Larger buttons */
    }
    
    /* Sidebar */
    .sidebar .sidebar-content { background: rgba(255,255,255,0.9); border-radius: 10px; padding: 20px; }
</style>
""", unsafe_allow_html=True)

# Load model/vectorizer with error handling (for text analysis)
try:
    model = pickle.load(open('fake_news_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    # NEW: Warn if model might be biased (optional check)
    if hasattr(model, 'classes_'):
        st.sidebar.warning(" Model may be biased if trained on imbalanced data. Retrain for better accuracy.")
except FileNotFoundError:
    st.error(" Model files not found. Please ensure 'fake_news_model.pkl' and 'vectorizer.pkl' are in the directory.")
    st.stop()

# Hero Section
st.markdown("""
<div class="hero">
    <h1>📰 Fake News Detection App</h1>
    <p>Harness the power of AI to verify news authenticity. Paste text or enter a URL for instant analysis.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for navigation and info (enhanced like a website menu)
with st.sidebar:
    st.title("🧭 Navigation")
    st.markdown("### Features")
    st.info("• Text Analysis: Paste news content directly.\n• URL Analysis: Fetch and analyze articles from links.\n• Confidence Metrics: Get detailed prediction scores.")
    st.markdown("### How It Works")
    st.info("Our AI model, trained on vast datasets, classifies news as Real or Fake based on linguistic patterns.")
    st.markdown("### Tips for Accuracy")
    st.markdown("- Use full articles for better results.\n- Cross-check with multiple sources.\n- Note: AI predictions are not infallible.")
    st.markdown("---")
    st.markdown("**Built with  using Streamlit & ML.**")
    # Add a simple contact or feedback section
    st.markdown("### Feedback")
    feedback = st.text_area("Share your thoughts:", height=80)
    if st.button("Submit Feedback"):
        if feedback.strip():
            # Save feedback to a file
            with open('feedback.txt', 'a') as f:
                f.write(f"{datetime.now()}: {feedback}\n")
            st.success("Thank you for your feedback! It has been saved.")
        else:
            st.warning("Please enter some feedback before submitting.")

# Function to perform prediction for text
def predict_news(text, source_type, source_url=None):
    if not text or text.strip() == "":
        st.warning("⚠️ No text to analyze! Please paste content first.")
        return
    with st.spinner("🤖 Analyzing the news... Please wait."):
        time.sleep(1)  # Simulate processing time for better UX
        
        # Clean the text
        ps = PorterStemmer()
        cleaned_text = re.sub('[^a-zA-Z]', ' ', text).lower().split()
        cleaned_text = [ps.stem(word) for word in cleaned_text if word not in stopwords.words('english')]
        cleaned_text = ' '.join(cleaned_text)
        
        transformed_news = vectorizer.transform([cleaned_text]).toarray()
        result = model.predict(transformed_news)[0].upper()
        
        # Confidence threshold
        confidence = 0
        if hasattr(model, 'predict_proba'):
            prob = model.predict_proba(transformed_news)[0]
            confidence = max(prob) * 100
            if confidence < 60:
                st.warning("🤔 Prediction is uncertain. Please verify manually.")
                result = "UNCERTAIN"
        
        # Display result
        if result == "FAKE":
            st.error(f"🚨 This news is *{result}*! It might be misleading. Consider verifying from trusted sources.")
        elif result == "REAL":
            st.success(f"✅ This news is *{result}*! It appears legitimate.")
        
        # Confidence visualization
        if hasattr(model, 'predict_proba') and result != "UNCERTAIN":
            st.info(f"📊 Confidence Level: {confidence:.2f}%")
            st.progress(int(confidence))
            st.markdown(f"<div style='text-align: center; font-size: 1.5em; color: {'red' if result == 'FAKE' else 'green'};'>Reliability Gauge</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='background: linear-gradient(90deg, {'#ff4d4d' if result == 'FAKE' else '#4CAF50'} 0%, #ddd {100-confidence:.1f}%); height: 20px; border-radius: 10px;'></div>", unsafe_allow_html=True)
            
            # Add to history
            if 'history' not in st.session_state:
                st.session_state.history = []
            entry = {
                'timestamp': datetime.now(),
                'type': source_type,
                'source': source_url if source_url else 'Pasted Text',
                'result': result,
                'confidence': confidence,
                'text_preview': text[:100] + '...' if len(text) > 100 else text
            }
            st.session_state.history.append(entry)

# Main content with tabs
tab1, tab2, tab3 = st.tabs(["📝 Paste Text", "🔗 Enter URL", "📈 History & Stats"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📝 Analyze News Text")
    st.markdown("Paste the full news article below for accurate detection.")
    news = st.text_area(
        "News Text:",
        placeholder="E.g., 'Breaking: Scientists discover new planet...'",
        height=150,
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        predict_clicked = st.button("🔍 Predict", type="primary", key="predict_text")
    with col2:
        clear_clicked = st.button("🗑️ Clear", key="clear_text")
    
    if clear_clicked:
        st.rerun()
    
    if predict_clicked:
        predict_news(news, "Text")
    
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔗 Analyze News URL")
    st.markdown("Enter a URL to fetch and analyze the article content automatically.")
    url = st.text_input(
        "Article URL:",
        placeholder="E.g., https://example.com/news-article",
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        fetch_predict_clicked = st.button("🔍 Fetch & Predict", type="primary", key="fetch_predict_url")
    with col2:
        clear_url_clicked = st.button("🗑️ Clear", key="clear_url")
    
    if clear_url_clicked:
        st.rerun()
    
    if fetch_predict_clicked:
        with st.spinner("🤖 Fetching and analyzing URL... Please wait."):
            time.sleep(1)  # Simulate processing
            result_data = analyze_url(url)
            
            if "error" in result_data:
                st.error(f" {result_data['error']}")
            else:
                st.info(f"📄 **Article Title:** {result_data['title']}")
                
                if result_data['uncertain']:
                    st.warning("🤔 Prediction is uncertain. Please verify manually.")
                elif result_data['result'] == "FAKE":
                    st.error(f" This news is *{result_data['result']}*! It might be misleading. Consider verifying from trusted sources.")
                elif result_data['result'] == "REAL":
                    st.success(f"✅ This news is *{result_data['result']}*! It appears legitimate.")
                
                if result_data['confidence'] > 0:
                    st.info(f"📊 Confidence Level: {result_data['confidence']:.2f}%")
                    st.progress(int(result_data['confidence']))
                    st.markdown(f"<div style='text-align: center; font-size: 1.5em; color: {'red' if result_data['result'] == 'FAKE' else 'green'};'>Reliability Gauge</div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='background: linear-gradient(90deg, {'#ff4d4d' if result_data['result'] == 'FAKE' else '#4CAF50'} 0%, #ddd {100-result_data['confidence']:.1f}%); height: 20px; border-radius: 10px;'></div>", unsafe_allow_html=True)
                
                # Add to history
                if 'history' not in st.session_state:
                    st.session_state.history = []
                entry = {
                    'timestamp': datetime.now(),
                    'type': 'URL',
                    'source': url,
                    'result': result_data['result'],
                    'confidence': result_data['confidence'],
                    'text_preview': result_data['text_preview']
                }
                st.session_state.history.append(entry)
    
    st.markdown('</div>', unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 History & Stats")
    if 'history' in st.session_state and st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df)
        
        # Simple stats
        total = len(df)
        fake_count = len(df[df['result'] == 'FAKE'])
        real_count = len(df[df['result'] == 'REAL'])
        st.markdown(f"**Total Analyses:** {total}")
        st.markdown(f"**Fake News Detected:** {fake_count}")
        st.markdown(f"**Real News Detected:** {real_count}")
        
        # Chart
        fig = px.pie(values=[fake_count, real_count], names=['Fake', 'Real'], title='News Classification Distribution')
        st.plotly_chart(fig)
    else:
        st.info("No history yet. Analyze some news to see stats here!")
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="footer">
    <p>© MADE BY SATVIR SINGH. | Powered by AI & Streamlit</p>
</div>
""", unsafe_allow_html=True)