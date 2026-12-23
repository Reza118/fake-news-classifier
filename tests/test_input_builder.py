import pytest
import pandas as pd
from fake_news.pipeline import input_builder as ib

def test_input_builder_combined_mode():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', '', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = ib.build_model_input(test_df, ib.Mode.COMBINED)

    assert processed_df.iloc[0] == 'Breaking News! [SEP] Original TEXT!'
    assert processed_df.iloc[1] == 'B [SEP] News B'
    assert processed_df.iloc[2] == ' [SEP] News C'

def test_input_builder_only_title():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', '', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = ib.build_model_input(test_df, ib.Mode.TITLE)

    assert processed_df.iloc[0] == 'Breaking News!'
    assert processed_df.iloc[1] == 'B'
    assert processed_df.iloc[2] == ''

def test_input_builder_only_text():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', '', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = ib.build_model_input(test_df, ib.Mode.TEXT)

    assert processed_df.iloc[0] == 'Original TEXT!'
    assert processed_df.iloc[1] == 'News B'
    assert processed_df.iloc[2] == 'News C'

def test_input_builder_only_title_using_string():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', '', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })
    processed_df = ib.build_model_input(test_df, 'title')

    assert processed_df.iloc[0] == 'Breaking News!'
    assert processed_df.iloc[1] == 'B'
    assert processed_df.iloc[2] == ''

def test_input_builder_invalid_mode():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'title': ['Breaking News!', 'B', '', 'D'],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })

    with pytest.raises(ValueError):
        ib.build_model_input(test_df, 'body')

def test_input_builder_invalid_dataframe():
    test_df = pd.DataFrame({
        'label': [1, 0, 0, 1],
        'text': ['Original TEXT!', 'News B', 'News C', 'News D'],
        'subject': ['News'] * 4,
        'date': [
            'December 31, 2017',
            'February 31, 2017',
            'https://example.com',
            ''
        ]
    })

    with pytest.raises(ValueError):
        ib.build_model_input(test_df, 'title')