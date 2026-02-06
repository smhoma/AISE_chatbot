import os

# PROMPT_DIR = os.path.join(os.path.dirname(__file__), "../prompts")

class Summarizer:
    """Business logic for text summarization using LLM."""
    def __init__(self, llm_client=None):
        self.client = llm_client