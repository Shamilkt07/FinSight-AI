##This script ensures the text is ready for AI processing (removing noise).

import re


class TextCleaner:
    @staticmethod
    def clean(text: str) -> str:
        """
        Cleans raw text: lowercase, remove URLs, remove special chars.
        """
        if not isinstance(text, str):
            return ""

        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

        # 3. Remove tickers ($AAPL) and mentions (@user)
        text = re.sub(r"\$\w+|\@\w+", "", text)

        # 4. Keep only letters and numbers
        text = re.sub(r"[^a-zA-Z0-9\s]", "", text)

        # 5. Trim whitespace
        text = text.strip()

        return text
