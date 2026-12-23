from enum import Enum
import pandas as pd

class Mode(str, Enum):
    TITLE = "title"
    TEXT = "text"
    COMBINED = "combined"

def build_model_input(df, mode: str | Mode = Mode.COMBINED):
    """
    Build model input from selected text columns.

    Args:
        df (pd.DataFrame): Input DataFrame.
        mode (str): Input mode: 'title', 'text', or 'combined'.

    Returns:
        pd.Series: Text input for the model.

    Raises:
        ValueError: If mode is invalid or required columns are missing.
    """
    try:
        mode = Mode(mode)
    except ValueError:
        raise ValueError(f"Unsupported mode: {mode}")
    match mode:
        case Mode.TITLE:
            if Mode.TITLE.value not in df.columns:
                raise ValueError(f"Missing required column: '{Mode.TITLE.value}'")
            return df[Mode.TITLE.value]
        case Mode.TEXT:
            if Mode.TEXT.value not in df.columns:
                raise ValueError(f"Missing required column: '{Mode.TEXT.value}'")
            return df[Mode.TEXT.value]
        case Mode.COMBINED:
            if Mode.TITLE.value not in df.columns or Mode.TEXT.value not in df.columns:
                raise ValueError(f"Missing required column: '{Mode.TITLE.value}' or '{Mode.TEXT.value}'")
            return df[Mode.TITLE.value].str.cat(df[Mode.TEXT.value], sep=' [SEP] ')
        case _:
            raise ValueError(f"Unsupported mode: {mode}")