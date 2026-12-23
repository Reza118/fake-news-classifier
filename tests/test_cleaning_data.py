from fake_news.data.cleaning import clean_dataset
import pandas as pd
import pytest

# Functionality test
def test_clean_dataset():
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

    cleaned_df, removed_df, report = clean_dataset(test_df)

    assert cleaned_df.shape[0] == 1
    assert removed_df.shape[0] == 3

# Data integrity test
def test_clean_dataset_preserves_valid_records():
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

    cleaned_df, removed_df, report = clean_dataset(test_df)

    assert cleaned_df['title'].tolist() == ['A']

# Report test
def test_clean_dataset_report():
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
    
    cleaned_df, removed_df, report = clean_dataset(test_df)

    assert report.get('original_rows') == test_df.shape[0]
    assert report.get('cleaned_rows') == cleaned_df.shape[0]
    assert report.get('removed_rows') == removed_df.shape[0]

# Input Preservation Test
def test_clean_dataset_does_not_modify_input():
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
    test_df_origin = test_df.copy()    
    cleaned_df, removed_df, report = clean_dataset(test_df)
    pd.testing.assert_frame_equal(test_df, test_df_origin)

# Empty Data Frame Test
def test_clean_dataset_empty_dataframe():
    test_df = pd.DataFrame({
                'label': pd.Series(dtype='int64'),
                'title': pd.Series(dtype='str'),
                'text': pd.Series(dtype='str'),
                'subject': pd.Series(dtype='str'),
                'date': pd.Series(dtype='str')
            })
        
    cleaned_df, removed_df, report = clean_dataset(test_df)

    assert cleaned_df.empty
    assert removed_df.empty
    assert report.get('original_rows') == test_df.shape[0]
    assert report.get('cleaned_rows') == cleaned_df.shape[0]
    assert report.get('removed_rows') == removed_df.shape[0]

# 'date' column missing Test
def test_clean_dataset_missing_date_column():
    test_df = pd.DataFrame({
                    'label': pd.Series(dtype='int64'),
                    'title': pd.Series(dtype='str'),
                    'text': pd.Series(dtype='str'),
                    'subject': pd.Series(dtype='str')
                })
            
    with pytest.raises(ValueError, match="Missing required column"):
        clean_dataset(test_df)