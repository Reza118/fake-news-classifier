import pandas as pd

# Module-level constant
DATE_PATTERN = (
    r'^(?:'
    r'[A-Za-z]+ \d{1,2}, \d{4}'
    r'|\d{1,2}-[A-Za-z]{3}-\d{2}'
    r')$'
)
''''

'''
def clean_dataset(df):
    """
        Cleans a fake-news DataFrame by removing records
        with invalid date values.

        Args:
            df (pd.DataFrame): Input DataFrame containing a
                required 'date' column.

        Returns:
            tuple:
                cleaned_df (pd.DataFrame): Records with valid dates.
                removed_df (pd.DataFrame): Records with invalid dates.
                report (dict): Row counts for original, cleaned,
                    and removed DataFrames.

        Raises:
            ValueError: If the required 'date' column is missing.
    """
    if 'date' not in df.columns:
        raise ValueError("Missing required column: 'date'")
    # match the records which have correct date formats. Either 'Month day, year' or 'day-Month-year'
    is_date = df['date'].str.strip().str.match(
        DATE_PATTERN,
        case=False,
        na=False
    )
    parsed_dates = pd.to_datetime(
        df.loc[is_date, 'date'].str.strip(),
        format='mixed',
        errors='coerce'
    )
    valid_dates = pd.Series(False, index=df.index)
    valid_dates.loc[is_date] = parsed_dates.notna()

    # use boolean masking to separate cleaned and removed data frames
    cleaned_df = df[valid_dates].copy()
    removed_df = df[~valid_dates].copy()

    report = {
        "original_rows": df.shape[0],
        "cleaned_rows": cleaned_df.shape[0],
        "removed_rows": removed_df.shape[0]
    }

    return cleaned_df, removed_df, report