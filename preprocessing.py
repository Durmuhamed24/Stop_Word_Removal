"""
preprocessing.py
----------------
Core NLP preprocessing, stopword removal, statistics, visualization,
and Naive Bayes evaluation utilities for the Stopword Removal Tool.
"""

from collections import Counter
import csv
from pathlib import Path
import re
from typing import Optional

import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


# Default path to the bundled Urdu stopwords file
DEFAULT_URDU_STOPWORDS_PATH = Path(__file__).resolve().parent / "urdu_stopwords.txt"


def ensure_nltk_resources() -> None:
    """Download required NLTK datasets if they are not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def load_text(source: str, is_file: bool = False) -> str:
    """
    Load text either directly from a string or from a .txt file.

    Args:
        source: Raw text string or path to a .txt file.
        is_file: Set to True if `source` is a file path.

    Returns:
        The loaded text as a string.
    """
    if not is_file:
        return source.strip()

    file_path = Path(source)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    return file_path.read_text(encoding="utf-8").strip()


def clean_text(text: str, language: str = "english") -> str:
    """
    Normalize text by lowercasing and removing punctuation, numbers, and extra spaces.

    Args:
        text: Raw input text.
        language: 'english' or 'urdu'.

    Returns:
        Cleaned text string.
    """
    # Step 1: Lowercase (affects English; leaves Urdu script unchanged)
    cleaned = text.lower()

    # Step 2: Remove ASCII and Urdu/Arabic digits
    cleaned = re.sub(r"[0-9\u0660-\u0669\u06F0-\u06F9]+", " ", cleaned)

    # Step 3: Remove punctuation while preserving language characters and spaces
    if language.lower() == "urdu":
        # Keep Urdu/Arabic Unicode block (\u0600-\u06FF) and whitespace
        cleaned = re.sub(r"[^\u0600-\u06FF\s]", " ", cleaned)
    else:
        # Keep English letters and whitespace
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)

    # Step 4: Collapse multiple spaces/newlines into a single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize(text: str) -> list[str]:
    """
    Split cleaned text into word tokens using NLTK's word_tokenize.

    Args:
        text: Cleaned text string.

    Returns:
        List of word tokens.
    """
    ensure_nltk_resources()
    if not text:
        return []
    return word_tokenize(text)


def load_stopwords(
    language: str = "english",
    custom_stopwords: Optional[list[str]] = None,
    urdu_file: Path | str = DEFAULT_URDU_STOPWORDS_PATH,
) -> set[str]:
    """
    Build a combined stopword set for English or Urdu, plus any custom stopwords.

    Args:
        language: 'english' or 'urdu'.
        custom_stopwords: Optional list of extra stopwords to remove.
        urdu_file: Path to the Urdu stopwords .txt file.

    Returns:
        A set of lowercase stopwords.
    """
    ensure_nltk_resources()
    stop_set: set[str] = set()

    if language.lower() == "urdu":
        urdu_path = Path(urdu_file)
        if not urdu_path.exists():
            raise FileNotFoundError(f"Urdu stopwords file not found: {urdu_path}")
        words = urdu_path.read_text(encoding="utf-8").splitlines()
        stop_set.update(w.strip() for w in words if w.strip())
    else:
        stop_set.update(stopwords.words("english"))

    if custom_stopwords:
        stop_set.update(w.strip().lower() for w in custom_stopwords if w.strip())

    return stop_set


def remove_stopwords(
    tokens: list[str], stopword_set: set[str]
) -> tuple[list[str], list[str]]:
    """
    Filter out stopwords from a list of tokens.

    Args:
        tokens: Input list of word tokens.
        stopword_set: Set of stopwords to remove.

    Returns:
        Tuple of (filtered_tokens, removed_stopwords_list).
    """
    filtered_tokens: list[str] = []
    removed_list: list[str] = []

    for token in tokens:
        if token in stopword_set:
            removed_list.append(token)
        else:
            filtered_tokens.append(token)

    return filtered_tokens, removed_list


def stem_tokens(tokens: list[str]) -> list[str]:
    """
    Apply Porter Stemming to reduce words to their root stem.

    Args:
        tokens: List of word tokens.

    Returns:
        List of stemmed tokens.
    """
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """
    Apply WordNet Lemmatization to reduce words to their dictionary base form.

    Args:
        tokens: List of word tokens.

    Returns:
        List of lemmatized tokens.
    """
    ensure_nltk_resources()
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(token) for token in tokens]


def show_statistics(
    tokens_before: list[str],
    tokens_after: list[str],
    removed_list: list[str],
    plot_chart: bool = True,
    save_plot_path: Optional[str] = None,
) -> dict:
    """
    Print word-count statistics, removed stopwords, top-10 word frequencies,
    and optionally display/save a matplotlib bar chart comparing before vs. after.

    Args:
        tokens_before: Tokens before stopword removal.
        tokens_after: Tokens after stopword removal.
        removed_list: Stopwords that were removed.
        plot_chart: Whether to generate a matplotlib bar chart.
        save_plot_path: Optional path to save the chart image (e.g., 'freq_chart.png').

    Returns:
        Dictionary containing summary statistics and top-10 frequencies.
    """
    total_before = len(tokens_before)
    total_after = len(tokens_after)
    removed_count = len(removed_list)
    reduction_pct = (removed_count / total_before * 100.0) if total_before > 0 else 0.0

    top_before = Counter(tokens_before).most_common(10)
    top_after = Counter(tokens_after).most_common(10)

    print("\n" + "=" * 55)
    print("STOPWORD REMOVAL STATISTICS")
    print("=" * 55)
    print(f"Total words before : {total_before}")
    print(f"Total words after  : {total_after}")
    print(f"Stopwords removed  : {removed_count}")
    print(f"Reduction          : {reduction_pct:.2f}%")
    print(f"Removed stopwords  : {removed_list}")

    print("\nTop 10 Most Frequent Words (Before):")
    for word, count in top_before:
        print(f"  {word:<15} {count}")

    print("\nTop 10 Most Frequent Words (After):")
    for word, count in top_after:
        print(f"  {word:<15} {count}")

    if plot_chart and (top_before or top_after):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        # Before chart
        if top_before:
            words_b, counts_b = zip(*top_before)
            axes[0].barh(list(reversed(words_b)), list(reversed(counts_b)), color="#4C72B0")
        axes[0].set_title("Top 10 Words (Before Stopword Removal)")
        axes[0].set_xlabel("Frequency")

        # After chart
        if top_after:
            words_a, counts_a = zip(*top_after)
            axes[1].barh(list(reversed(words_a)), list(reversed(counts_a)), color="#55A868")
        axes[1].set_title("Top 10 Words (After Stopword Removal)")
        axes[1].set_xlabel("Frequency")

        plt.tight_layout()
        if save_plot_path:
            plt.savefig(save_plot_path, dpi=150)
            print(f"\n[Saved frequency chart to: {save_plot_path}]")
        else:
            plt.show()
        plt.close(fig)

    return {
        "total_before": total_before,
        "total_after": total_after,
        "removed_count": removed_count,
        "reduction_pct": round(reduction_pct, 2),
        "top_before": top_before,
        "top_after": top_after,
    }


def _get_builtin_sms_dataset() -> tuple[list[str], list[int]]:
    """
    Provide a small, built-in SMS Spam/Ham dataset (40 messages) so the
    Naive Bayes evaluation works offline without requiring manual downloads.
    """
    samples = [
        ("spam", "Congratulations! You have won a free lottery ticket worth $1000. Call now to claim your prize!"),
        ("spam", "URGENT! Your mobile number has been selected for a cash reward. Click the link to claim today."),
        ("spam", "Win a brand new iPhone! Reply YES to this message to enter the exclusive contest now."),
        ("spam", "Free entry in 2 a weekly competition to win FA Cup final tickets. Text WIN to 80085."),
        ("spam", "You are awarded a $500 shopping voucher! Visit our website and enter your code immediately."),
        ("spam", "Claim your free holiday package to Dubai! Limited time offer, call our toll free number now."),
        ("spam", "Lowest mortgage rates available now! Apply online in 2 minutes and get instant approval."),
        ("spam", "Hot deal! Buy 1 get 2 free on all electronics this weekend only. Click here to shop now."),
        ("spam", "Your bank account needs urgent verification. Click this secure link to update your password."),
        ("spam", "Congratulations! You won 5000 bonus points. Redeem your free gift card before midnight."),
        ("spam", "Get rich quick! Work from home and earn $500 a day with zero experience required."),
        ("spam", "Exclusive offer just for you: 80% discount on luxury watches. Order now while stocks last."),
        ("spam", "Reminder: You have an unclaimed parcel waiting. Pay a small fee at this link to schedule delivery."),
        ("spam", "Text CASH to 55512 to receive your instant loan approval up to $2000 today."),
        ("spam", "Final notice! Your subscription is expiring. Renew now to get 3 months free service."),
        ("spam", "Winner! You have been picked for a free cruise trip. Call 0800-123-456 to confirm."),
        ("spam", "Cheap medicines available online without prescription. Fast shipping, order today!"),
        ("spam", "You have 1 new voicemail from an unknown number. Click here to listen for free."),
        ("spam", "Earn extra income every week by completing simple online surveys. Sign up for free now."),
        ("spam", "Alert! Suspicious login detected. Verify your identity immediately to avoid account suspension."),
        ("ham", "Hey, are we still meeting at the university library at 3 pm for the NLP project?"),
        ("ham", "Can you please send me the lecture notes from today's software engineering class?"),
        ("ham", "I will be a little late to the lab because of heavy traffic on Shahrah-e-Faisal."),
        ("ham", "Don't forget to bring your laptop and charger tomorrow for the presentation."),
        ("ham", "Mom asked if you want to have dinner at home tonight or order biryani."),
        ("ham", "Just finished writing the preprocessing module. Let me know when you are free to review it."),
        ("ham", "Happy birthday! Wishing you a wonderful year ahead filled with success and happiness."),
        ("ham", "Could you pick up some milk and bread on your way back from campus?"),
        ("ham", "The assignment deadline has been extended to Friday evening, so we have extra time."),
        ("ham", "Thanks for helping me debug that Python error earlier, it works great now!"),
        ("ham", "Let's grab coffee after the exam and discuss how the paper went."),
        ("ham", "I am at the bookstore right now. Do you need any notebooks or pens?"),
        ("ham", "Please check your email, the professor just uploaded the updated syllabus."),
        ("ham", "See you at the seminar hall in ten minutes. Save a seat for me."),
        ("ham", "My phone battery is almost dead, I will call you once I reach home."),
        ("ham", "Good morning! Hope you have a productive day at university today."),
        ("ham", "Did you understand the difference between stemming and lemmatization in today's lecture?"),
        ("ham", "We should practice our presentation slides together before Monday morning."),
        ("ham", "Sorry I missed your call, I was in a meeting with my project supervisor."),
        ("ham", "Let me know when you reach the station so I can come pick you up."),
    ]
    texts = [msg for _, msg in samples]
    labels = [1 if label == "spam" else 0 for label, _ in samples]
    return texts, labels


def _load_kaggle_sms_dataset(dataset_path: str) -> tuple[list[str], list[int]]:
    """
    Load a Kaggle SMS Spam Collection file (supports tab-separated SMSSpamCollection
    or comma-separated spam.csv with v1/v2 columns).
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    texts: list[str] = []
    labels: list[int] = []

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="latin-1") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            for row in reader:
                if len(row) >= 2 and row[0].strip().lower() in ("ham", "spam"):
                    labels.append(1 if row[0].strip().lower() == "spam" else 0)
                    texts.append(row[1].strip())
    else:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2 and parts[0].strip().lower() in ("ham", "spam"):
                labels.append(1 if parts[0].strip().lower() == "spam" else 0)
                texts.append(parts[1].strip())

    if not texts:
        raise ValueError(f"No valid ham/spam rows found in {path}")
    return texts, labels


def run_naive_bayes_evaluation(dataset_path: Optional[str] = None) -> dict:
    """
    Compare Naive Bayes classification accuracy with and without stopword removal.

    Args:
        dataset_path: Optional path to Kaggle SMS Spam Collection (.csv or .txt/.tsv).
                      Uses a built-in 40-message SMS dataset if None.

    Returns:
        Dictionary with accuracy scores and vocabulary sizes.
    """
    if dataset_path:
        texts, labels = _load_kaggle_sms_dataset(dataset_path)
        source_name = Path(dataset_path).name
    else:
        texts, labels = _get_builtin_sms_dataset()
        source_name = "Built-in SMS Spam/Ham Sample (40 messages)"

    english_stops = load_stopwords("english")

    # Clean all messages first
    cleaned_texts = [clean_text(t, language="english") for t in texts]

    # Create a version with stopwords removed
    no_stop_texts = [
        " ".join(remove_stopwords(tokenize(t), english_stops)[0])
        for t in cleaned_texts
    ]

    # Use identical train/test split indices for a fair comparison
    indices = list(range(len(cleaned_texts)))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.25, random_state=42, stratify=labels
    )

    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]

    # Model 1: Without stopword removal
    vec_with = CountVectorizer()
    X_train_with = vec_with.fit_transform([cleaned_texts[i] for i in train_idx])
    X_test_with = vec_with.transform([cleaned_texts[i] for i in test_idx])
    clf_with = MultinomialNB()
    clf_with.fit(X_train_with, y_train)
    acc_with = accuracy_score(y_test, clf_with.predict(X_test_with))

    # Model 2: With stopword removal
    vec_without = CountVectorizer()
    X_train_without = vec_without.fit_transform([no_stop_texts[i] for i in train_idx])
    X_test_without = vec_without.transform([no_stop_texts[i] for i in test_idx])
    clf_without = MultinomialNB()
    clf_without.fit(X_train_without, y_train)
    acc_without = accuracy_score(y_test, clf_without.predict(X_test_without))

    vocab_with = len(vec_with.vocabulary_)
    vocab_without = len(vec_without.vocabulary_)

    print("\n" + "=" * 55)
    print("MINI EVALUATION: NAIVE BAYES SPAM CLASSIFIER")
    print("=" * 55)
    print(f"Dataset                     : {source_name}")
    print(f"Total messages              : {len(texts)} (Train: {len(train_idx)}, Test: {len(test_idx)})")
    print(f"Vocabulary (with stopwords) : {vocab_with} unique words")
    print(f"Vocabulary (no stopwords)   : {vocab_without} unique words")
    print(f"Accuracy WITHOUT removal    : {acc_with * 100:.2f}%")
    print(f"Accuracy WITH removal       : {acc_without * 100:.2f}%")

    return {
        "dataset": source_name,
        "vocab_with_stopwords": vocab_with,
        "vocab_without_stopwords": vocab_without,
        "accuracy_without_removal": round(acc_with * 100, 2),
        "accuracy_with_removal": round(acc_without * 100, 2),
    }

