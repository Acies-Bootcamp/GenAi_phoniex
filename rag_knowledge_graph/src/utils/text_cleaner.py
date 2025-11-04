import re

BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*Dear Customer Support Team\s*,", re.IGNORECASE),
    re.compile(r"^\s*I hope this message reaches you well\s*\.", re.IGNORECASE),
    re.compile(r"^\s*Thank you for reaching out\s*,", re.IGNORECASE),
    # Add any other common opening phrases you find in your dataset here
]

def clean_text(text: str) -> str:
    """
    Removes common boilerplate phrases from the beginning of a text string
    and strips leading/trailing whitespace.

    Args:
        text: The input string to clean.

    Returns:
        The cleaned string.
    """
    if not isinstance(text, str):
        return ""
    cleaned_text = text
    for pattern in BOILERPLATE_PATTERNS:
        # re.sub() finds the pattern and replaces it with an empty string
        cleaned_text = pattern.sub("", cleaned_text).strip()
    cleaned_text = re.sub(r'\s*\n\s*', ' ', cleaned_text)

    return cleaned_text.strip()