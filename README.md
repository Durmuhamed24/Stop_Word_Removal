# Stopword Removal Tool NLP Project

A clean, modular Python 3 NLP tool built with **NLTK**, **scikit-learn**, and **matplotlib** for text preprocessing, English & Urdu stopword removal, stemming/lemmatization, word-frequency visualization, and Naive Bayes classification evaluation.

## Project Structure

```text
stopword_tool/
├── main.py                  # Interactive CLI & argument-based runner
├── web_app.py               # Lightweight web UI server (http://127.0.0.1:8000)
├── templates/
│   └── index.html           # Responsive web UI (English/Urdu, charts, NB eval)
├── preprocessing.py         # Modular NLP functions & Naive Bayes evaluation
├── urdu_stopwords.txt       # 60 common Urdu stopwords (UTF-8)
├── sample_input.txt         # Sample English text file for testing
├── stopword_tool_colab.py   # Single-file Google Colab version (cell-separated)
├── requirements.txt         # Python dependencies
└── README.md                # Setup, usage, and presentation guide
```

## Setup & Installation (macOS / VS Code)

```bash
cd stopword_tool
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run

### 1. Launch the Web UI (Recommended)
```bash
python3 web_app.py
```
Then open `http://127.0.0.1:8000` in your browser (it opens automatically).

### 2. Run the Built-in CLI Demo (English + Urdu + Naive Bayes Evaluation)
```bash
python3 main.py --demo --save-chart freq_chart.png
```

### 2. Interactive Mode
```bash
python3 main.py
```

### 3. Process a `.txt` File via CLI
```bash
python3 main.py --file sample_input.txt --lang english --mode both --eval
```

### 4. Google Colab
Open `stopword_tool_colab.py` in VS Code (Jupyter Interactive Window) or copy each `# %%` cell into [Google Colab](https://colab.research.google.com/).

## Pipeline Explanation (For Presentation)

1. **Input Handling (`load_text`)**: Reads raw text typed by the user or loads UTF-8 text from a `.txt` file.
2. **Text Cleaning (`clean_text`)**: Converts text to lowercase, removes numbers and punctuation (preserving Urdu Unicode characters when `language="urdu"`), and collapses extra whitespace.
3. **Tokenization (`tokenize`)**: Uses NLTK's `word_tokenize` to split cleaned text into individual word tokens.
4. **Stopword Removal (`load_stopwords`, `remove_stopwords`)**: Filters out high-frequency, low-information words using NLTK's English list, our 60-word `urdu_stopwords.txt`, and optional custom stopwords.
5. **Normalization (`stem_tokens`, `lemmatize_tokens`)**:
   - **Porter Stemming**: Strips word suffixes heuristically (e.g., `building` → `build`, `frequencies` → `frequenc`). Fast, but may produce non-dictionary roots.
   - **WordNet Lemmatization**: Uses a vocabulary and morphological analysis to return valid dictionary base forms (e.g., `frequencies` → `frequency`).
6. **Statistics & Visualization (`show_statistics`)**: Computes word counts before/after, % reduction, and plots the Top 10 most frequent words before and after removal using `matplotlib`.
7. **Mini Evaluation (`run_naive_bayes_evaluation`)**: Trains a `MultinomialNB` spam classifier with `CountVectorizer` before and after stopword removal to demonstrate reduced vocabulary size and classification performance.

