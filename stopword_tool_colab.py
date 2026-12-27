# %% [markdown]
# # Stopword Removal Tool — Google Colab Version
# **Course:** Natural Language Processing (BS Software Engineering, SMIU)
#
# This single-file notebook implements:
# 1. Input handling (direct text or `.txt` file upload)
# 2. Text cleaning, NLTK tokenization, stopword removal (English + Urdu + custom), Porter Stemming, and WordNet Lemmatization
# 3. Statistics + Top 10 word frequency bar charts (Before vs. After)
# 4. Mini Evaluation using Naive Bayes (`MultinomialNB`) with and without stopword removal

# %% [markdown]
# ## 1. Install & Import Dependencies

# %%
# In Google Colab, nltk, scikit-learn, and matplotlib are pre-installed.
# Uncomment the line below if running in a fresh environment:
# !pip install -q nltk scikit-learn matplotlib

from collections import Counter
from pathlib import Path
import re

import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

print("NLTK resources and libraries are ready!")

# %% [markdown]
# ## 2. Define Urdu Stopwords & Core Preprocessing Functions

# %%
URDU_STOPWORDS = {
    "کا", "کے", "کی", "کو", "میں", "سے", "پر", "ہے", "ہیں", "تھا",
    "تھے", "تھی", "ہو", "ہوتا", "ہوتی", "ہوتے", "گیا", "گئی", "گئے", "اور",
    "یا", "لیکن", "مگر", "اگر", "تو", "بھی", "ہی", "نہ", "نہیں", "کیا",
    "کون", "کب", "کہاں", "کیوں", "کیسے", "یہ", "وہ", "اس", "ان", "جو",
    "جس", "جن", "اپنا", "اپنے", "اپنی", "کر", "کرنا", "کرتے", "کرتی", "رہا",
    "رہے", "رہی", "ساتھ", "لیے", "تک", "بعد", "پہلے", "ایک", "سب", "کچھ",
}


def load_text(source: str, is_file: bool = False) -> str:
    """Load text from a string or a .txt file."""
    if not is_file:
        return source.strip()
    return Path(source).read_text(encoding="utf-8").strip()


def clean_text(text: str, language: str = "english") -> str:
    """Lowercase text and remove numbers, punctuation, and extra spaces."""
    cleaned = text.lower()
    cleaned = re.sub(r"[0-9\u0660-\u0669\u06F0-\u06F9]+", " ", cleaned)
    if language.lower() == "urdu":
        cleaned = re.sub(r"[^\u0600-\u06FF\s]", " ", cleaned)
    else:
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Tokenize cleaned text using NLTK word_tokenize."""
    return word_tokenize(text) if text else []


def remove_stopwords(
    tokens: list[str], language: str = "english", custom_stopwords: list[str] | None = None
) -> tuple[list[str], list[str]]:
    """Remove English or Urdu stopwords plus optional custom stopwords."""
    stop_set = set(URDU_STOPWORDS) if language.lower() == "urdu" else set(stopwords.words("english"))
    if custom_stopwords:
        stop_set.update(w.strip().lower() for w in custom_stopwords if w.strip())

    filtered = [t for t in tokens if t not in stop_set]
    removed = [t for t in tokens if t in stop_set]
    return filtered, removed


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter Stemmer to tokens."""
    stemmer = PorterStemmer()
    return [stemmer.stem(t) for t in tokens]


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """Apply WordNet Lemmatizer to tokens."""
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def show_statistics(tokens_before: list[str], tokens_after: list[str], removed_list: list[str]) -> None:
    """Display word-count stats, reduction %, and a matplotlib bar chart."""
    total_before = len(tokens_before)
    total_after = len(tokens_after)
    removed_count = len(removed_list)
    reduction_pct = (removed_count / total_before * 100.0) if total_before else 0.0

    top_before = Counter(tokens_before).most_common(10)
    top_after = Counter(tokens_after).most_common(10)

    print(f"Total words before : {total_before}")
    print(f"Total words after  : {total_after}")
    print(f"Stopwords removed  : {removed_count} ({reduction_pct:.2f}% reduction)")
    print(f"Removed stopwords  : {removed_list}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if top_before:
        wb, cb = zip(*top_before)
        axes[0].barh(list(reversed(wb)), list(reversed(cb)), color="#4C72B0")
    axes[0].set_title("Top 10 Words (Before)")

    if top_after:
        wa, ca = zip(*top_after)
        axes[1].barh(list(reversed(wa)), list(reversed(ca)), color="#55A868")
    axes[1].set_title("Top 10 Words (After)")

    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 3. Run English & Urdu Examples

# %%
english_sample = (
    "Natural Language Processing is one of the most exciting fields in Artificial "
    "Intelligence! In 2026, students at SMIU are building smart tools that clean "
    "noisy text, remove common stopwords, and analyze word frequencies. "
    "The quick brown fox jumps over the lazy dog, and the dog is not very happy "
    "about the noise in the data."
)

cleaned_en = clean_text(english_sample, language="english")
tokens_en = tokenize(cleaned_en)
filtered_en, removed_en = remove_stopwords(tokens_en, language="english", custom_stopwords=["smiu"])
stemmed_en = stem_tokens(filtered_en)
lemmatized_en = lemmatize_tokens(filtered_en)

print("Original :", english_sample)
print("Cleaned  :", " ".join(filtered_en))
print("Stemmed  :", " ".join(stemmed_en))
print("Lemmatized:", " ".join(lemmatized_en))
show_statistics(tokens_en, filtered_en, removed_en)

# %%
urdu_sample = (
    "یہ ایک قدرتی زبان کی پروسیسنگ کا منصوبہ ہے اور ہم اس میں غیر ضروری الفاظ "
    "کو ختم کر رہے ہیں تاکہ متن صاف ہو جائے۔"
)
cleaned_ur = clean_text(urdu_sample, language="urdu")
tokens_ur = tokenize(cleaned_ur)
filtered_ur, removed_ur = remove_stopwords(tokens_ur, language="urdu")
print("Urdu Original:", urdu_sample)
print("Urdu Filtered:", " ".join(filtered_ur))
print("Urdu Removed :", removed_ur)

# %% [markdown]
# ## 4. Mini Evaluation: Naive Bayes Classifier (With vs. Without Stopwords)

# %%
samples = [
    ("spam", "Congratulations! You have won a free lottery ticket worth $1000. Call now to claim your prize!"),
    ("spam", "URGENT! Your mobile number has been selected for a cash reward. Click the link to claim today."),
    ("spam", "Win a brand new iPhone! Reply YES to this message to enter the exclusive contest now."),
    ("spam", "You are awarded a $500 shopping voucher! Visit our website and enter your code immediately."),
    ("spam", "Claim your free holiday package to Dubai! Limited time offer, call our toll free number now."),
    ("spam", "Hot deal! Buy 1 get 2 free on all electronics this weekend only. Click here to shop now."),
    ("spam", "Your bank account needs urgent verification. Click this secure link to update your password."),
    ("spam", "Get rich quick! Work from home and earn $500 a day with zero experience required."),
    ("spam", "Text CASH to 55512 to receive your instant loan approval up to $2000 today."),
    ("spam", "Final notice! Your subscription is expiring. Renew now to get 3 months free service."),
    ("ham", "Hey, are we still meeting at the university library at 3 pm for the NLP project?"),
    ("ham", "Can you please send me the lecture notes from today's software engineering class?"),
    ("ham", "Don't forget to bring your laptop and charger tomorrow for the presentation."),
    ("ham", "Just finished writing the preprocessing module. Let me know when you are free to review it."),
    ("ham", "The assignment deadline has been extended to Friday evening, so we have extra time."),
    ("ham", "Thanks for helping me debug that Python error earlier, it works great now!"),
    ("ham", "Please check your email, the professor just uploaded the updated syllabus."),
    ("ham", "Did you understand the difference between stemming and lemmatization in today's lecture?"),
    ("ham", "We should practice our presentation slides together before Monday morning."),
    ("ham", "Let me know when you reach the station so I can come pick you up."),
]

texts = [clean_text(msg, "english") for _, msg in samples]
labels = [1 if lbl == "spam" else 0 for lbl, _ in samples]
texts_no_stop = [" ".join(remove_stopwords(tokenize(t), "english")[0]) for t in texts]

idx = list(range(len(texts)))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=42, stratify=labels)
y_train = [labels[i] for i in train_idx]
y_test = [labels[i] for i in test_idx]

vec1 = CountVectorizer()
clf1 = MultinomialNB().fit(vec1.fit_transform([texts[i] for i in train_idx]), y_train)
acc1 = accuracy_score(y_test, clf1.predict(vec1.transform([texts[i] for i in test_idx])))

vec2 = CountVectorizer()
clf2 = MultinomialNB().fit(vec2.fit_transform([texts_no_stop[i] for i in train_idx]), y_train)
acc2 = accuracy_score(y_test, clf2.predict(vec2.transform([texts_no_stop[i] for i in test_idx])))

print(f"Vocabulary size WITH stopwords   : {len(vec1.vocabulary_)}")
print(f"Vocabulary size WITHOUT stopwords: {len(vec2.vocabulary_)}")
print(f"Naive Bayes Accuracy WITHOUT removal: {acc1 * 100:.2f}%")
print(f"Naive Bayes Accuracy WITH removal   : {acc2 * 100:.2f}%")

