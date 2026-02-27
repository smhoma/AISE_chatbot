import os
import gradio as gr

from app.use_cases.summarizer import Summarizer
from app.use_cases.classifier import TextClassifier
from infra.llm.client import OpenAIClient, GeminiClient, ModelTimeoutError
from infra.llm.ollama_client import OllamaClient

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "app/prompts")
prompt_files = [f for f in os.listdir(PROMPT_DIR) if f.endswith(".txt")]


def get_client(model_choice):
    if model_choice == "Ollama":
        return OllamaClient()
    if isinstance(model_choice, str) and model_choice.startswith("gemini-"):
        return GeminiClient(model_name=model_choice)
    return OpenAIClient()


# -------- Summarization --------
def summarize_text(input_text, model_choice, prompt_choice):
    client = get_client(model_choice)
    summarizer = Summarizer(llm_client=client)

    prompt_path = os.path.join(PROMPT_DIR, prompt_choice)
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = prompt_template.format(text_to_summarize=input_text)
    return summarizer.client.predict(prompt)


# -------- Classification --------
def classify_text(input_text, model_choice, prompt_choice):
    client = get_client(model_choice)
    classifier = TextClassifier(llm_client=client)

    prompt_path = os.path.join(PROMPT_DIR, prompt_choice)
    with open(prompt_path, "r", encoding="utf-8") as f:
        prompt_template = f.read()

    prompt = prompt_template.format(text=input_text)
    return classifier.client.predict(prompt)


# -------- Translation --------
def translate_text(input_text, model_choice, destination_language):
    client = get_client(model_choice)
    prompt_template = "Translate the following text to {language}:\n\n{text}"

    prompt = prompt_template.format(text=input_text, language=destination_language)
    return client.predict(prompt)


# -------- Transcription --------
def transcribe_audio(audio_file, model_choice):
    if not audio_file:
        return "Please upload an audio file first."
    if model_choice == "Ollama":
        return "Transcription with Ollama is not implemented in this project."

    client = get_client(model_choice)
    try:
        return client.transcribe(audio_file, model=model_choice)
    except ModelTimeoutError as e:
        return str(e)
    except Exception as e:
        return f"Transcription failed: {e}"

# -------- Edit Transcription --------
def edit_transcription(transcription_text, model_choice):
    client = get_client(model_choice)
    prompt_template = "Edit the following transcription text for clarity and correctness. do not delete any of its content at all:\n\n{text}"
    prompt = prompt_template.format(text=transcription_text)
    return client.predict(prompt)

# -------- Save Output --------
def save_output(transcription_text, audio_file, suffix=""):
    if not transcription_text or not audio_file:
        return "Error: Missing transcription or audio file"
    
    # Get the base name without extension
    file_name = os.path.splitext(os.path.basename(audio_file))[0]
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{file_name}{suffix}.txt")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcription_text)
    
    return f"Output saved to {output_path}"

# -------- UI --------
with gr.Blocks(title="AI Text Engine") as demo:

    gr.Markdown("# 🧠 AI Text Engine\nSummarization & Classification")

    with gr.Tabs():

        # -------- Tab 1: Summarization --------
        with gr.Tab("Summarization"):
            gr.Interface(
                fn=summarize_text,
                inputs=[
                    gr.Textbox(lines=10, label="Input Text"),
                    gr.Dropdown(["OpenAI", "Ollama"], value="OpenAI", label="Model"),
                    gr.Dropdown(
                        [p for p in prompt_files if p.startswith("summarization")],
                        label="Prompt"
                    ),
                ],
                outputs=gr.Textbox(lines=10, label="Summary"),
            )

        # -------- Tab 2: Classification --------
        with gr.Tab("Text Classification"):
            gr.Interface(
                fn=classify_text,
                inputs=[
                    gr.Textbox(lines=6, label="Input Text"),
                    gr.Dropdown(["OpenAI", "Ollama"], value="OpenAI", label="Model"),
                    gr.Dropdown(
                        [p for p in prompt_files if p.startswith("classification")],
                        label="Prompt"
                    ),
                ],
                outputs=gr.Textbox(label="Category"),
            )

        # -------- Tab 3: Translation --------
        with gr.Tab("Translation"):
            gr.Interface(
                fn=translate_text,
                inputs=[
                    gr.Textbox(lines=6, label="Input Text"),
                    gr.Dropdown(["OpenAI", "Ollama"], value="OpenAI", label="Model"),
                    gr.Dropdown(
                        ['Persian', 'Spanish', 'French', 'German', 'Chinese', 'Japanese', 'Russian', 'Arabic', 'English'],
                        label="Destination Language"
                    ),
                ],
                outputs=gr.Textbox(label="Translated Text"),
            )
    
        # -------- Tab 4: Transcription --------
        with gr.Tab("Audio Transcription"):
        #     gr.Interface(
        #         fn=transcribe_audio,
        #         inputs=[
        #             gr.Audio(label="Upload Audio", type="filepath"),
        #             gr.Dropdown(["gpt-4o-transcribe", "gemini-3-pro-preview", "groq.whisper-large-v3", "Ollama"],
        #                         value="gemini-3-pro-preview",
        #                         label="Model"),
        #         ],
        #         outputs=gr.Textbox(lines=10, label="Transcription"),
        #     )
            
            
            audio_input = gr.File(
                label="Upload Audio (wav/mp3/mp4)",
                type="filepath",
                file_types=[".wav", ".mp3", ".mp4"],
            )
            model_dropdown = gr.Dropdown(["gpt-4o-transcribe", "whisper-1", "groq.whisper-large-v3", "gemini-3.1-pro-preview", "Ollama"],
                                         value="gpt-4o-transcribe",
                                         label="Model")
            
            with gr.Row():
                transcribe_button = gr.Button("Transcribe")
                edit_button = gr.Button("Edit Transcription")
                save_status = gr.Textbox(label="Status", interactive=False)
            
            with gr.Row():
                transcription_output = gr.Textbox(lines=10, label="Transcription")
                editted_output = gr.Textbox(lines=10, label="Edited Transcription")
            
            with gr.Row():
                save_button_transcribe = gr.Button("Save Transcribe to File")
                save_button_edit = gr.Button("Save Edited Transcribe to File")
            
            transcribe_button.click(
                fn=transcribe_audio,
                inputs=[audio_input, model_dropdown],
                outputs=transcription_output
            )
            
            save_button_transcribe.click(
                fn=save_output,
                inputs=[transcription_output, audio_input],
                outputs=save_status
            )

            edit_button.click(
                fn=edit_transcription,
                inputs=[transcription_output, model_dropdown],
                outputs=editted_output
            )

            save_button_edit.click(
                fn=lambda transcription_text, audio_file: save_output(
                    transcription_text, audio_file, "_edited"
                ),
                inputs=[editted_output, audio_input],
                outputs=save_status
            )
            
if __name__ == "__main__":
    demo.launch()
