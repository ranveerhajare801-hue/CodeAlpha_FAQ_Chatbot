import json
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure NLTK resources
for pkg in ['punkt', 'stopwords']:
    try:
        if pkg == 'punkt':
            nltk.data.find('tokenizers/punkt')
        else:
            nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg)

# Load FAQ
with open('faq_data.json', 'r', encoding='utf-8') as f:
    faq_data = json.load(f)
questions = [item['question'] for item in faq_data]
answers = [item['answer'] for item in faq_data]

stop_words = set(stopwords.words('english'))
punct_table = str.maketrans('', '', string.punctuation)

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t.translate(punct_table) for t in tokens]
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    return ' '.join(tokens)

processed_questions = [preprocess(q) for q in questions]
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)
THRESHOLD = 0.2

def get_answer(query):
    processed = preprocess(query)
    q_vec = vectorizer.transform([processed])
    sims = cosine_similarity(q_vec, question_vectors).flatten()
    idx = sims.argmax()
    if sims[idx] >= THRESHOLD:
        return answers[idx]
    else:
        return "Sorry, I don't know the answer."

# Test known and unknown
print('KNOWN:', get_answer('What is artificial intelligence?'))
print('UNKNOWN:', get_answer('What is the capital of France?'))
