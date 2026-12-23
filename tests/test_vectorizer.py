from fake_news.features import vectorizers
from sklearn.feature_extraction.text import TfidfVectorizer

def test_vectorizer_output_validation():
    assert isinstance(vectorizers.build_tfidf_vectorizer(), TfidfVectorizer)

def test_vectorizer_ngram_range():
    vectorizer = vectorizers.build_tfidf_vectorizer(
        ngram_range=(1, 2)
    )

    assert getattr(vectorizer, "ngram_range") == (1, 2)

def test_vectorizer_default_ngram_range():
    vectorizer = vectorizers.build_tfidf_vectorizer()

    assert getattr(vectorizer, "ngram_range") == (1, 1)