from fake_news.preprocessing.text_cleaning import clean_text


def preprocess_dataframe(
    df,
    columns=('title', 'text'),
    **cleaning_options
):
    """
    Preprocess selected text columns in a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame.
        columns (tuple): Names of columns to preprocess.
        **cleaning_options: Options passed to clean_text().

    Returns:
        pd.DataFrame: A processed copy of the input DataFrame.

    Raises:
        ValueError: If one or more requested columns are missing.
    """
    processed_df = df.copy()

    missing_columns = set(columns) - set(processed_df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    
    for column in columns:
        processed_df[column] = processed_df[column].apply(
            lambda value: clean_text(value, **cleaning_options)
    )
    return processed_df