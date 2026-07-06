# AI FAQ Chatbot for CodeAlpha Internship

## Project Overview

This is a **fully‑functional** Streamlit chatbot that answers frequently asked questions (FAQs) about Artificial Intelligence, Machine Learning, Data Science, Python, and the CodeAlpha AI Internship. It uses **NLTK** for text preprocessing, **scikit‑learn** TF‑IDF vectorization, and **cosine similarity** to match user queries with the most relevant FAQ answer.

## Features
- Interactive chat‑style interface with **chat history** stored in `st.session_state`.
- **Sidebar** displaying project information and technologies used.
- **Send** and **Clear Chat** buttons.
- Automatic download of required NLTK resources (`punkt`, `stopwords`).
- Text preprocessing: lower‑casing, tokenization, stop‑word removal, punctuation stripping.
- TF‑IDF vectorizer + cosine similarity for robust matching.
- Configurable similarity **threshold** (default 0.2). Returns a friendly fallback message when no good match is found.
- Modular, well‑commented Python code.
- Ready for GitHub upload and CodeAlpha submission.

## Technologies Used
- **Python 3.10+**
- **Streamlit** – rapid UI development
- **NLTK** – natural language preprocessing
- **scikit‑learn** – TF‑IDF vectorizer & cosine similarity
- **JSON** – FAQ data storage

## Installation

1. **Clone the repository** (or copy the project folder).
2. Open a terminal in the project root directory.
3. (Optional) Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\Scripts\activate
   ```
4. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
   This will also install NLTK data on first run.

## Running the Application

```bash
streamlit run app.py
```
A web browser will open at `http://localhost:8501` displaying the chatbot UI.

## Project Structure
```
CodeAlpha_FAQ_Chatbot/
├── app.py                # Streamlit UI and chatbot logic
├── faq_data.json         # 20+ curated FAQs
├── requirements.txt      # Python dependencies
├── README.md             # Documentation (this file)
└── .gitignore            # Ignored files for Git
```

## Screenshots
*(Add screenshots after running the app – placeholder images can be generated later.)*

## Future Improvements
- Add **unit tests** for preprocessing and similarity functions.
- Expand the FAQ dataset and enable **dynamic updates** via a simple admin interface.
- Incorporate **embeddings** (e.g., Sentence‑Transformers) for richer semantic matching.
- Deploy to a cloud platform (Streamlit Community Cloud, Heroku, etc.).

## License

This project is released under the **MIT License** – see the `LICENSE` file for details.

---

*Happy coding and good luck with the CodeAlpha AI Internship!*
