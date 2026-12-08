"""
Chat interface for pdfqa. Upload a PDF on the left, ask questions on the right.

    python app.py

then open http://127.0.0.1:7860 in a browser.
"""

import os

import gradio as gr

from pdfqa import DEFAULT_MODEL, PdfIndex, Reader, not_found, sentence_around

SAMPLE_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "kerala.pdf")

print(f"Loading {DEFAULT_MODEL} ...")
reader = Reader(DEFAULT_MODEL)


def load_pdf(path):
    if not path:
        return None, "No PDF loaded yet.", []
    try:
        index = PdfIndex(path)
    except SystemExit as err:          # PdfIndex exits when the PDF has no text
        return None, f"⚠️ {err}", []
    except Exception as err:
        return None, f"⚠️ Couldn't read that file: {err}", []

    name = os.path.basename(path)
    pages = max(c.page for c in index.chunks)
    status = f"✅ **{name}** is ready ({pages} pages, {len(index.chunks)} chunks). Ask away."
    return index, status, []           # empty list clears the old chat


def load_sample():
    return load_pdf(SAMPLE_PDF)


def reply(question, index):
    if index is None:
        return "Please upload a PDF first. / ആദ്യം ഒരു PDF അപ്‌ലോഡ് ചെയ്യുക."

    hits = index.search(question, k=5)
    if not hits:
        return not_found(question)

    best = reader.find_answer(question, [chunk for chunk, _ in hits])
    if best is None or best.score <= 0 or not best.text:
        return not_found(question)

    context = sentence_around(best.chunk.text, best.start, best.end)
    return (
        f"**{best.text}**\n\n"
        f"> {context}\n\n"
        f"<sub>Page {best.chunk.page} · confidence {best.score:.2f}</sub>"
    )


def chat(message, history, index):
    message = message.strip()
    if not message:
        return history, ""
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply(message, index)},
    ]
    return history, ""


with gr.Blocks(title="PDF Q&A") as demo:
    gr.Markdown(
        "## PDF Q&A\n"
        "Upload a PDF and ask questions about it in English or Malayalam. "
        "Answers are copied straight from the document, with the page they came from."
    )
    index_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            pdf_file = gr.File(label="Upload a PDF", file_types=[".pdf"], type="filepath")
            sample_btn = gr.Button("Or try the sample (Kerala, Malayalam + English)")
            status = gr.Markdown("No PDF loaded yet.")

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=460, label="Chat")
            with gr.Row():
                question = gr.Textbox(
                    placeholder="Ask a question... / ഒരു ചോദ്യം ചോദിക്കൂ...",
                    show_label=False, scale=5, autofocus=True,
                )
                send = gr.Button("Send", variant="primary", scale=1)
            gr.Examples(
                examples=[
                    "കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?",
                    "കേരളത്തിൽ എത്ര ജില്ലകളുണ്ട്?",
                    "How long is the Periyar river?",
                ],
                inputs=question,
                label="Example questions for the sample PDF",
            )

    pdf_file.upload(load_pdf, pdf_file, [index_state, status, chatbot])
    pdf_file.clear(lambda: (None, "No PDF loaded yet.", []), None, [index_state, status, chatbot])
    sample_btn.click(load_sample, None, [index_state, status, chatbot])
    question.submit(chat, [question, chatbot, index_state], [chatbot, question])
    send.click(chat, [question, chatbot, index_state], [chatbot, question])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
