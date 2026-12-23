import re
import string

REMOVE_HTML_PATTERN = r'<.*?>'
REMOVE_URL_PATTERN = r'(https?://|www\.)\S+'
translator = str.maketrans('', '', string.punctuation)
REUTERS_PATTERN = r'^\s*[^.\n]*?\(Reuters\)\s*-\s*'

def clean_text(
    text,
    lowercase = False,
    remove_html = False,
    remove_urls = False,
    remove_punctuation = False,
    normalize_whitespace = False,
    remove_reuters_marker = False
):

    """
    Clean a text string using configurable preprocessing options.

    Args:
        text (str): Input text to be cleaned.
        lowercase (bool): Convert text to lowercase. Defaults to False.
        remove_html (bool): Remove HTML tags. Defaults to False.
        remove_urls (bool): Remove HTTP, HTTPS, and WWW URLs. Defaults to False.
        remove_punctuation (bool): Remove ASCII punctuation characters.
            Defaults to False.
        normalize_whitespace (bool): Replace consecutive whitespace
            characters with a single space. Defaults to False.

    Returns:
        str: Cleaned text. Returns an empty string for non-string
            or empty input.

    Notes:
        Each preprocessing operation can be independently enabled
        or disabled.
    """

    if not isinstance(text, str):
        return ""

    text = text.strip()
    if not text:
        return ""

    if lowercase:
        text = text.lower()

    if remove_html:
        text = re.sub(REMOVE_HTML_PATTERN, '', text)

    if remove_urls:
        text = re.sub(REMOVE_URL_PATTERN, '', text)

    if remove_punctuation:
        text = text.translate(translator)

    if normalize_whitespace:
        text = " ".join(text.split())
        
    # This part was added after first training. 'Reuters' could potentialy bias the learning!
    if remove_reuters_marker:
            text = re.sub(REUTERS_PATTERN, '', text, flags=re.IGNORECASE)
    return text
    