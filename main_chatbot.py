import gradio as gr

"""demo = gr.load_chat("http://localhost:11434/v1/", model="llama3.2", token="***")

demo.launch()"""

import random
import time

def random_response(message, history):
    return random.choice(["Yes", "No"])


def alternatingly_agree(message, history):
    if len([h for h in history if h['role'] == "assistant"]) % 2 == 0:
        print(10 * "-")
        print("History:\n", history)
        print(10 * "-")
        print("Message:\n", message)
        print(10 * "-")
        return f"Yes, I do think that: {message}"
    else:
        return "I don't think so"
    

def slow_echo(message, history):
    for i in range(len(message)):
        time.sleep(0.3)
        yield "You typed: " + message[: i+1]

def echo(message, history, system_prompt, tokens):
    response = f"System prompt: {system_prompt}\n Message: {message}."
    for i in range(min(len(response), int(tokens))):
        time.sleep(0.05)
        yield response[: i + 1]

"""gr.ChatInterface(
    fn=slow_echo, 
).launch()"""

"""gr.ChatInterface(
    random_response,
    chatbot=gr.Chatbot(height=300),
    textbox=gr.Textbox(placeholder="Ask me a yes or no question", container=False, scale=7),
    title="Yes Man",
    description="Ask Yes Man any question",
    examples=["Hello", "Am I cool?", "Are tomatoes vegetables?"],
    cache_examples=True,
).launch(theme="ocean")"""

def echo(message, history, system_prompt, tokens):
    response = f"System prompt: {system_prompt}\n Message: {message}."
    for i in range(min(len(response), int(tokens))):
        time.sleep(0.05)
        yield response[: i + 1]

gr.ChatInterface(
    echo,
    additional_inputs=[
        gr.Textbox("You are helpful AI.", label="System Prompt"),
        gr.Slider(10, 100),
    ],
).launch()