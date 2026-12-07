# Text normalization for a RAG pipeline (simple version)
#
#   pip install emoji contractions textblob nltk spacy
#   python -m textblob.download_corpora
#   python -m spacy download en_core_web_sm 

import re
import string

import emoji
import contractions
import nltk
import spacy
import spacy.cli
from textblob import TextBlob
from nltk.corpus import wordnet
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

class TextNormalizer:

    URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
    HTML_PATTERN = re.compile(r"<[^>]+>")

    def __init__(self, text):
        self.original_text = text   # keeps the untouched text
        self.text = text            # this one changes after every step

        # stemmers and lemmatizers (same objects as in your notebooks)
        self.porter_stemmer = PorterStemmer()
        self.lancaster_stemmer = LancasterStemmer()
        self.snowball_stemmer = SnowballStemmer('english')
        self.lemmatizer = WordNetLemmatizer()

    # ---------- cleaning steps ----------
    def lower(self):
        self.text = self.text.lower()
        return self.text

    def remove_extra_spaces(self):
        self.text = re.sub(r"\s+", " ", self.text).strip()
        return self.text

    def remove_emojis(self):
        self.text = emoji.replace_emoji(self.text, '')
        return self.text

    def remove_special_characters(self):
        self.text = re.sub(r"[^A-Za-z0-9\s.,!?'\":;\-]", "", self.text)
        return self.text

    def remove_urls(self):
        self.text = self.URL_PATTERN.sub("", self.text)
        return self.text

    def remove_html_tags(self):
        self.text = self.HTML_PATTERN.sub(" ", self.text)
        return self.text

    def remove_duplicate_sentences(self):
        sentences = re.split(r"(?<=[.!?])\s+", self.text.strip())
        seen, unique = set(), []
        for sentence in sentences:
            key = re.sub(r"\W+", " ", sentence).strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(sentence.strip())
        self.text = " ".join(unique)
        return self.text

    def expand_contractions(self):
        self.text = contractions.fix(self.text)
        return self.text

    def correct_spelling(self):
        self.text = str(TextBlob(self.text).correct())
        return self.text

    def remove_punctuation(self):
        pun = string.punctuation
        self.text = re.sub(f'[{pun}]', '', self.text)
        return self.text

    # ---------- stemming (NLTK) ----------
    # stem() works on one word at a time, so we split the text into words,
    # stem each word, and join them back into one string.
    def stem_porter(self):
        words = self.text.split()
        self.text = " ".join([self.porter_stemmer.stem(word) for word in words])
        return self.text

    def stem_lancaster(self):
        # Lancaster cuts suffixes more aggressively, so words can look meaningless
        words = self.text.split()
        self.text = " ".join([self.lancaster_stemmer.stem(word) for word in words])
        return self.text

    def stem_snowball(self):
        # Snowball works like Porter but supports many languages
        words = self.text.split()
        self.text = " ".join([self.snowball_stemmer.stem(word) for word in words])
        return self.text

    # ---------- lemmatization ----------
    def get_wordnet_pos(self, tag):
        # The lemmatizer treats every word as a noun by default.
        # So we convert the POS tag from nltk.pos_tag into a WordNet tag.
        if tag.startswith('V'):
            return wordnet.VERB
        if tag.startswith('J'):
            return wordnet.ADJ
        if tag.startswith('R'):
            return wordnet.ADV
        return wordnet.NOUN

    def lemmatize_nltk(self):
        # download the NLTK data only when this method is used
        # (if it is already downloaded, NLTK skips it)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)

        words = word_tokenize(self.text)        # split text into words
        tagged = nltk.pos_tag(words)            # [('removing', 'VBG'), ...]
        lemmas = []
        for word, tag in tagged:
            lemmas.append(self.lemmatizer.lemmatize(word, self.get_wordnet_pos(tag)))
        self.text = " ".join(lemmas)
        return self.text

    def lemmatize_spacy(self):
        # load the spaCy model only when this method is used
        # if the model is not downloaded yet, download it once and load it
        try:
            nlp = spacy.load('en_core_web_sm')
        except OSError:
            spacy.cli.download('en_core_web_sm')    # same as: python -m spacy download en_core_web_sm
            nlp = spacy.load('en_core_web_sm')
        tokens = nlp(self.text)
        # token.is_space skips the "\n" tokens that spaCy creates
        lemmas = [token.lemma_ for token in tokens if not token.is_space]
        self.text = " ".join(lemmas)
        return self.text

    # ---------- helper methods to ask the user ----------
    def ask_yes_no(self, question):
        # keeps asking until the user types y or n
        while True:
            answer = input(f"{question} (y/n): ").strip().lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            print("  Wrong input. Please type y or n.")

    def ask_choice(self, question, options):
        # options = [(name, method), (name, method), ...]
        # shows the numbered list and returns the (name, method) the user picks
        print(f"\n{question}")
        for number, (name, method) in enumerate(options, start=1):
            print(f"  {number}. {name}")
        while True:
            answer = input(f"Enter a number (1-{len(options)}): ").strip()
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return options[int(answer) - 1]
            print(f"  Wrong input. Please enter a number from 1 to {len(options)}.")

    # ---------- ask the user and apply the chosen steps ----------
    def get_cleaned_text(self):
        self.text = self.original_text
        applied = []

        cleaning_steps = [
            ("Remove HTML tags", self.remove_html_tags),
            ("Remove URLs", self.remove_urls),
            ("Remove emojis", self.remove_emojis),
            ("Expand contractions (don't -> do not)", self.expand_contractions),
            ("Remove duplicate sentences", self.remove_duplicate_sentences),
            ("Convert to lowercase", self.lower),
            ("Correct spelling (TextBlob)", self.correct_spelling),
            ("Remove special characters", self.remove_special_characters),
            ("Remove punctuation", self.remove_punctuation),
            ("Remove extra spaces", self.remove_extra_spaces),
        ]

        # ---------- PART 1: cleaning steps ----------
        print("\n===== PART 1: CLEANING STEPS =====")
        total = len(cleaning_steps)
        for number, (name, method) in enumerate(cleaning_steps, start=1):
            if self.ask_yes_no(f"[{number}/{total}] Apply '{name}'?"):
                method()
                applied.append(name)

        # ---------- PART 2: stemming or lemmatization ----------
        print("\n===== PART 2: STEMMING / LEMMATIZATION =====")
        print("Stemming      : cuts the word ending      (studies -> studi)")
        print("Lemmatization : gives the dictionary word (studies -> study)")

        if self.ask_yes_no("\nDo you want to apply stemming or lemmatization?"):
            technique, _ = self.ask_choice(
                "What do you want to apply?",
                [("Stemming", None), ("Lemmatization", None)],
            )

            if technique == "Stemming":
                name, method = self.ask_choice(
                    "Which stemmer do you want to use?",
                    [
                        ("Porter    (standard, most used)", self.stem_porter),
                        ("Lancaster (most aggressive, words may look meaningless)", self.stem_lancaster),
                        ("Snowball  (like Porter, supports many languages)", self.stem_snowball),
                    ],
                )
                applied.append("Stemming - " + name.split()[0])
            else:
                name, method = self.ask_choice(
                    "Which lemmatizer do you want to use?",
                    [
                        ("NLTK  (WordNet + part-of-speech tags)", self.lemmatize_nltk),
                        ("spaCy (faster, used in most production projects)", self.lemmatize_spacy),
                    ],
                )
                applied.append("Lemmatization - " + name.split()[0])

            method()

        if "Remove extra spaces" not in applied:
            self.text = self.text.strip()

        print("\n===== DONE =====")
        print("Applied steps:", ", ".join(applied) if applied else "None")
        return self.text      # text with only the steps the user chose


if __name__ == "__main__":
    with open("note.txt", "r", encoding="utf-8") as f:
        text = f.read()

    normalizer = TextNormalizer(text)
    cleaned = normalizer.get_cleaned_text()
    print("\nCleaned text:\n", cleaned)