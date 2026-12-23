from sklearn.feature_extraction.text import TfidfVectorizer

def build_tfidf_vectorizer(ngram_range=(1, 1)):
    return TfidfVectorizer(ngram_range=ngram_range)

# def vectorize_text(train_texts, val_texts, ngram_range):
#     vectorizer = build_tfidf_vectorizer(ngram_range=ngram_range)
#     X_train = vectorizer.fit_transform(train_texts)
#     X_val = vectorizer.transform(val_texts)