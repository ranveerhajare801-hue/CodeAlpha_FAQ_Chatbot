import json
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Ensure NLTK resources are available
nltk_packages = ['punkt', 'stopwords']
for pkg in nltk_packages:
    try:
        if pkg == 'punkt':
            nltk.data.find('tokenizers/punkt')
        elif pkg == 'punkt_tab':
            nltk.data.find('tokenizers/punkt_tab')
        else:
            nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg)

# Load FAQs
FAQ_PATH = 'faq_data.json'
with open(FAQ_PATH, 'r', encoding='utf-8') as f:
    faq_data = json.load(f)
questions = [item['question'] for item in faq_data]
answers = [item['answer'] for item in faq_data]

# Text preprocessing
stop_words = set(stopwords.words('english'))
punct_table = str.maketrans('', '', string.punctuation)

def preprocess(text):
    # Lowercase
    text = text.lower()
    # Tokenize
    tokens = word_tokenize(text)
    # Remove punctuation
    tokens = [t.translate(punct_table) for t in tokens]
    # Remove non‑alphabetic tokens and stopwords
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    return ' '.join(tokens)

# Preprocess questions
processed_questions = [preprocess(q) for q in questions]

# TF‑IDF vectorizer
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

# Streamlit UI
st.set_page_config(page_title='AI FAQ Chatbot', layout='wide')

# Sidebar
with st.sidebar:
    st.title('🤖 AI FAQ Chatbot')
    st.markdown('**Technologies Used**')
    st.markdown('- Python 3.10+')
    st.markdown('- Streamlit')
    st.markdown('- NLTK')
    st.markdown('- scikit‑learn')
    st.markdown('- JSON')
    st.caption('CodeAlpha AI Internship – Task 2')

# Initialize chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Flag to clear input after sending
if st.session_state.get('clear_input', False):
    if 'user_input' in st.session_state:
        del st.session_state['user_input']
    st.session_state['clear_input'] = False

THRESHOLD = 0.2  # similarity threshold

def get_answer(user_query):
    processed_query = preprocess(user_query)
    query_vec = vectorizer.transform([processed_query])
    sims = cosine_similarity(query_vec, question_vectors).flatten()
    max_idx = sims.argmax()
    if sims[max_idx] >= THRESHOLD:
        return answers[max_idx]
    else:
        return "Sorry, I don't know the answer."

st.title('🧠 AI FAQ Chatbot')
st.write('Ask any question related to AI, ML, Python, Data Science, and more!')

# Chat display
chat_placeholder = st.empty()
with chat_placeholder.container():
    for role, text in st.session_state.chat_history:
        if role == 'user':
            st.markdown(f"**You:** {text}")
        else:
            st.markdown(f"**Bot:** {text}")
        st.write('---')

# Input area
col1, col2 = st.columns([4, 1])
with col1:
    user_input = st.text_input('Your question', key='user_input')
with col2:
    send = st.button('Send')
clear = st.button('Clear Chat')

if clear:
    st.session_state.chat_history = []
    st.rerun()

if send and user_input:
    # Append user message
    st.session_state.chat_history.append(('user', user_input))
    # Get bot response
    bot_reply = get_answer(user_input)
    st.session_state.chat_history.append(('bot', bot_reply))
    # Set flag to clear input on next run
    st.session_state.clear_input = True
    st.rerun()
