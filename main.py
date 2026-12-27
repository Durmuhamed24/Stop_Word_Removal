"""
main.py
-------
Command-line interface for the Stopword Removal Tool (BS Software Engineering, SMIU).
Supports both interactive mode and CLI flags (--demo, --file, --text, --lang, etc.).
"""

import argparse
from typing import Optional

from preprocessing import (
    clean_text,
    lemmatize_tokens,
    load_stopwords,
    load_text,
    remove_stopwords,
    run_naive_bayes_evaluation,
    show_statistics,
    stem_tokens,
    tokenize,
)

SAMPLE_ENGLISH_TEXT = (
    "Natural Language Processing is one of the most exciting fields in Artificial "
    "Intelligence! In 2026, students at SMIU are building smart tools that clean "
    "noisy text, remove common stopwords, and analyze word frequencies. "
    "The quick brown fox jumps over the lazy dog, and the dog is not very happy "
    "about the noise in the data."
)

SAMPLE_URDU_TEXT = (
    "یہ ایک قدرتی زبان کی پروسیسنگ کا منصوبہ ہے اور ہم اس میں غیر ضروری الفاظ "
    "کو ختم کر رہے ہیں تاکہ متن صاف ہو جائے۔ طلبہ یونیورسٹی میں محنت سے کام کرتے ہیں۔"
)


def run_pipeline(
    raw_text: str,
    language: str = "english",
    custom_stopwords: Optional[list[str]] = None,
    norm_mode: str = "lemmatize",
    plot_chart: bool = True,
    save_chart: Optional[str] = None,
) -> None:
    """Execute the full stopword removal pipeline and display results."""
    print("\n" + "=" * 55)
    print(f"PIPELINE INPUT ({language.upper()})")
    print("=" * 55)
    print(f"Original Text:\n{raw_text}")

    # Step 1: Clean text (lowercase, remove punctuation/numbers/extra spaces)
    cleaned = clean_text(raw_text, language=language)

    # Step 2: Tokenize into words
    tokens_before = tokenize(cleaned)

    # Step 3: Load stopwords and remove them
    stop_set = load_stopwords(language=language, custom_stopwords=custom_stopwords)
    tokens_after, removed_list = remove_stopwords(tokens_before, stop_set)

    # Step 4: Optional Stemming / Lemmatization (English)
    stemmed_tokens = None
    lemmatized_tokens = None
    if language.lower() == "english":
        if norm_mode in ("stem", "both"):
            stemmed_tokens = stem_tokens(tokens_after)
        if norm_mode in ("lemmatize", "both"):
            lemmatized_tokens = lemmatize_tokens(tokens_after)

    print("\n" + "=" * 55)
    print("CLEANED OUTPUT")
    print("=" * 55)
    print(f"Cleaned Text (no stopwords): {' '.join(tokens_after)}")
    if stemmed_tokens is not None:
        print(f"Stemmed Text (Porter)      : {' '.join(stemmed_tokens)}")
    if lemmatized_tokens is not None:
        print(f"Lemmatized Text (WordNet)  : {' '.join(lemmatized_tokens)}")

    # Step 5: Show statistics and bar chart
    show_statistics(
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        removed_list=removed_list,
        plot_chart=plot_chart,
        save_plot_path=save_chart,
    )


def interactive_menu() -> None:
    """Prompt the user interactively for text/file, language, and options."""
    print("=" * 55)
    print("   STOPWORD REMOVAL TOOL - NLP PROJECT (SMIU)")
    print("=" * 55)

    choice = input("Choose input source: [1] Type text  [2] Read .txt file: ").strip()
    if choice == "2":
        file_path = input("Enter path to .txt file: ").strip()
        raw_text = load_text(file_path, is_file=True)
    else:
        user_text = input("Enter your text: ").strip()
        raw_text = load_text(user_text, is_file=False)

    lang_choice = input("Language [english/urdu] (default: english): ").strip().lower()
    language = "urdu" if lang_choice == "urdu" else "english"

    custom_raw = input("Custom stopwords (comma-separated, or press Enter to skip): ").strip()
    custom_list = [w.strip() for w in custom_raw.split(",") if w.strip()] if custom_raw else None

    norm_mode = "none"
    if language == "english":
        norm_mode = input("Normalization [none/stem/lemmatize/both] (default: lemmatize): ").strip().lower()
        if norm_mode not in ("none", "stem", "lemmatize", "both"):
            norm_mode = "lemmatize"

    run_pipeline(
        raw_text=raw_text,
        language=language,
        custom_stopwords=custom_list,
        norm_mode=norm_mode,
        plot_chart=True,
    )

    eval_choice = input("\nRun Naive Bayes Spam Classifier evaluation? [y/N]: ").strip().lower()
    if eval_choice == "y":
        dataset_path = input("Path to Kaggle SMS dataset (.csv/.txt) or Enter for built-in sample: ").strip()
        run_naive_bayes_evaluation(dataset_path or None)


def main() -> None:
    """Parse CLI arguments or launch the interactive menu."""
    parser = argparse.ArgumentParser(description="Stopword Removal Tool (NLTK + scikit-learn)")
    parser.add_argument("--demo", action="store_true", help="Run a built-in English + Urdu demo and evaluation")
    parser.add_argument("--text", type=str, help="Raw input text string")
    parser.add_argument("--file", type=str, help="Path to a .txt input file")
    parser.add_argument("--lang", choices=["english", "urdu"], default="english", help="Input language")
    parser.add_argument("--custom", type=str, default="", help="Comma-separated custom stopwords")
    parser.add_argument(
        "--mode",
        choices=["none", "stem", "lemmatize", "both"],
        default="lemmatize",
        help="Normalization mode for English tokens",
    )
    parser.add_argument("--no-chart", action="store_true", help="Disable matplotlib chart display")
    parser.add_argument("--save-chart", type=str, default=None, help="Save chart to a PNG file instead of showing")
    parser.add_argument("--eval", action="store_true", help="Run Naive Bayes mini evaluation")
    parser.add_argument("--dataset", type=str, default=None, help="Optional Kaggle SMS dataset path")

    args = parser.parse_args()

    if args.demo:
        run_pipeline(
            raw_text=SAMPLE_ENGLISH_TEXT,
            language="english",
            custom_stopwords=["smiu"],
            norm_mode="both",
            plot_chart=not args.no_chart,
            save_chart=args.save_chart,
        )
        run_pipeline(
            raw_text=SAMPLE_URDU_TEXT,
            language="urdu",
            norm_mode="none",
            plot_chart=False,
        )
        run_naive_bayes_evaluation(args.dataset)
        return

    if args.text or args.file:
        raw_text = load_text(args.file if args.file else args.text, is_file=bool(args.file))
        custom_list = [w.strip() for w in args.custom.split(",") if w.strip()] if args.custom else None
        run_pipeline(
            raw_text=raw_text,
            language=args.lang,
            custom_stopwords=custom_list,
            norm_mode=args.mode,
            plot_chart=not args.no_chart,
            save_chart=args.save_chart,
        )
        if args.eval:
            run_naive_bayes_evaluation(args.dataset)
        return

    interactive_menu()


if __name__ == "__main__":
    main()

