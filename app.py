import os
from dotenv import load_dotenv
from typing import Optional
from fastapi import FastAPI
import gradio as gr
from duckduckgo_search import DDGS
from PIL import Image
import google.generativeai as genai

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize Gemini model
model = genai.GenerativeModel("models/gemini-2.5-flash")


# Live search function
def web_search(query: str, max_results: int = 3) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return "\n\n".join(f"{r['title']}\n{r['body']}\n{r['href']}" for r in results)
    except Exception as e:
        return f"(web search failed: {e})"


# Multimodal agent
def multimodal_agent(user_text: str, image_path: Optional[str] = None):
    live_info = web_search(user_text, max_results=3)

    prompt = f"""
    You are a helpful AI assistant agent.
    User asked: {user_text}

    Fresh search results (most up to date info, use this first!):
    {live_info}

    IMPORTANT: Always prioritize the search results above over your own knowledge. 
    """

    try:
        if image_path:
            image = Image.open(image_path)
            response = model.generate_content([prompt, image], request_options={"timeout": 300})
        else:
            response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        answer = f"Error: {e}"

    return answer, live_info


# Gradio interface wrapper
def gradio_interface(query, image):
    answer, sources = multimodal_agent(query, image)
    if sources.strip():
        sources_md = "### Sources\n" + "\n".join(
            [f"- {line}" for line in sources.splitlines() if line.strip()]
        )
    else:
        sources_md = "_No live sources found._"
    return answer, sources_md


# Gradio UI
def create_demo():
    with gr.Blocks() as demo:
        gr.Markdown("A Multimodal Agent (Live + Up-to-date)")

        with gr.Row():
            query = gr.Textbox(
                label="Enter your question",
                lines=4,
                placeholder="Type your question here..."
            )
            image = gr.Image(type="filepath", label="Upload an image (optional)")

        with gr.Row():
            answer = gr.Markdown(label="Agent's Answer")
            sources = gr.Markdown(label="Live Search Sources")

        submit = gr.Button("Ask Agent")
        submit.click(gradio_interface, inputs=[query, image], outputs=[answer, sources])

    return demo


# Create FastAPI app for Vercel
app = FastAPI()
demo = create_demo()
app = gr.mount_gradio_app(app, demo, path="/")

