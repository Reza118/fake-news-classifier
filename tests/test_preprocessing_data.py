from fake_news.preprocessing import data_preprocessing
import pandas as pd
import pytest

def test_preprocess_dataframe_unchanged():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['A', 'B', 'C', 'D'],
        'text': ['News A', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = data_preprocessing.preprocess_dataframe(test_df,
                                            columns=('title', 'text'),
                                            lowercase=False,
                                            remove_html=False,
                                            remove_urls=False,
                                            remove_punctuation=False,
                                            normalize_whitespace=False)

    pd.testing.assert_frame_equal(processed_df, test_df)
    assert processed_df['title'].iloc[0] == 'A'
    assert processed_df['subject'].equals(test_df['subject'])


def test_preprocess_dataframeـlowercase_and_removepunctuation():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['A', 'B', 'C', 'D'],
        'text': ['Breaking News!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = data_preprocessing.preprocess_dataframe(test_df,
                                            columns=('title', 'text'),
                                            lowercase=True,
                                            remove_html=False,
                                            remove_urls=False,
                                            remove_punctuation=True,
                                            normalize_whitespace=False)

    
    assert processed_df['text'][0] == "breaking news"
    with pytest.raises(ValueError):
        data_preprocessing.preprocess_dataframe(
            test_df,
            columns=('title', 'body')
        )

def test_preprocess_dataframeـone_column_test():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', 'C', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = data_preprocessing.preprocess_dataframe(test_df,
                                            columns=('title',),
                                            lowercase=True,
                                            remove_html=False,
                                            remove_urls=False,
                                            remove_punctuation=True,
                                            normalize_whitespace=False)

    assert processed_df['title'][0] == 'breaking news'
    assert processed_df['text'][0] == 'Original TEXT!'