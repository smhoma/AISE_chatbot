import os
import gradio as gr
from app.use_cases.summarizer import Summarizer
from infra.llm.client import OpenAIClient
from infra.llm.ollama_client import OllamaClient

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "app/prompts")
prompt_files = [f for f in os.listdir(PROMPT_DIR) if f.endswith(".txt")]

print(prompt_files)

def summarize_text(input_text, model_choice, prompt_choice):
    if model_choice == "OpenAI":
        client = OpenAIClient()
    else:  # Ollama
        client = OllamaClient()

    summarizer = Summarizer(llm_client=client)
    # Load selected prompt
    prompt_path = os.path.join(PROMPT_DIR, prompt_choice)
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    # Insert text dynamically
    prompt = prompt_template.format(text_to_summarize=input_text)
    return summarizer.client.predict(prompt)


iface = gr.Interface(
    fn=summarize_text,
    inputs=[
        gr.Textbox(lines=10, placeholder="Paste your text here...", label="Input Text"),
        gr.Dropdown(choices=["OpenAI", "Ollama"], value="OpenAI", label="Choose Model"),
        gr.Dropdown(choices=prompt_files, value=prompt_files[0], label="Choose Prompt")
    ],
    outputs=gr.Textbox(lines =10, label="Summary"),
    title="AI Summarization Chatbot",
    description="Select a model and prompt template, then paste your text to get a summary."
)

if __name__ == "__main__":
    iface.launch()
