# from fake_news.features import vectorizers
# from fake_news.data import cleaning
# from fake_news.preprocessing import text_cleaning
# from fake_news.preprocessing import data_preprocessing 
# import pandas as pd

# def test_vectorizer():
#     test_df = pd.DataFrame({
#         'label': [1, 0, 0, 1],
#         'title': ['Breaking News!', 'B', 'C', 'D'],
#         'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
#         'subject': ['News'] * 4,
#         'date': [
#             'December 31, 2017',
#             'February 31, 2017',
#             'https://example.com',
#             ''
#         ]
#     })
#     test_df, removed_df, report  = cleaning.clean_dataset(test_df)
#     test_df['text'] = text_cleaning.clean_text(test_df['text'])
#     test_df['title'] = text_cleaning.clean_text(test_df['title'])

#     processed_df = data_preprocessing.preprocess_dataframe(test_df,
#                                             columns=('title',),
#                                             lowercase=True,
#                                             remove_html=False,
#                                             remove_urls=False,
#                                             remove_punctuation=True,
#                                             normalize_whitespace=False)

#     vectorizers.TfidfVectorizer()

#     assert processed_df['title'][0] == 'breaking news'
#     assert processed_df['text'][0] == 'Original TEXT!' 