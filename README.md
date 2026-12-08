# pdfqa

A tool for asking questions about a PDF, in English or Malayalam. You can use it through a small chat interface in the browser or from the command line. It runs entirely on your own machine, with no API keys and no paid services.

It works in two steps. First, BM25 searches the PDF for the passages most related to your question. Then a multilingual question answering model reads those passages and picks out the exact words that answer it, along with the page number. If the model doesn't think any passage contains the answer, the tool says so instead of guessing.

```
pdfqa.py              retrieval, the QA model and the command line tool
app.py                chat interface (Gradio)
examples/kerala.pdf   sample PDF, 3 pages in Malayalam and 1 in English
```

## Setup

You need Python 3.10 or newer and about 2 GB of free disk space for PyTorch and the model.

1. Go into the project folder.

   ```bash
   cd assignment
   ```

2. Create a virtual environment and activate it.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows the second line is `.venv\Scripts\activate` instead.

3. Install the Python packages. This pulls the CPU-only build of PyTorch, which is much smaller than the default one.

   ```bash
   pip install -r requirements.txt
   ```

4. Install poppler. Without it, Malayalam text often comes out of the PDF garbled (see "Reading Malayalam PDFs" below). English PDFs work fine without it.

   ```bash
   sudo apt install poppler-utils      # Ubuntu / Debian
   brew install poppler                # macOS
   ```

The first time you run the tool, the QA model (`deepset/xlm-roberta-base-squad2`, about 1.1 GB) downloads from Hugging Face. After that it loads from disk.

## Running the chat interface

```bash
python app.py
```

Wait for the "Running on local URL" line, then open http://127.0.0.1:7860 in your browser. Upload a PDF on the left, or click the button to load the sample, and type your question in the box. Every answer shows the exact words from the document, the sentence they came from, and the page number.

Press Ctrl+C in the terminal to stop it.

## Running from the command line

Ask one question:

```bash
python pdfqa.py examples/kerala.pdf "കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?"
```

```
Answer: തിരുവനന്തപുരം  [p. 1]
From:   "കേരളത്തിന്റെ തലസ്ഥാനം തിരുവനന്തപുരം ആണ്."
Score:  4.89
```

Or leave out the question to ask several in a row. Press Enter on an empty line to quit.

```bash
python pdfqa.py examples/kerala.pdf
```

Options:

| Option | What it does |
|---|---|
| `--show-context` | prints the passages BM25 retrieved, with page numbers and scores |
| `-k 8` | retrieves 8 passages instead of 5 |
| `--min-score -1` | makes the model more willing to answer, and more likely to be wrong |
| `--no-model` | skips the QA model and returns the best matching sentences |
| `--model <name>` | uses a different Hugging Face QA model |
| `--chunk-words 120` | makes the chunks smaller |

## How it works

**Reading the PDF.** Text is pulled out page by page with poppler's `pdftotext`, or with `pypdf` if poppler isn't installed. Lines that show up on more than half the pages are removed, since those are almost always headers and footers like "Page 3 of 47".

**Chunking.** Each page is split into chunks of roughly 180 words. A chunk is always made of full sentences and never runs past the end of a page, so each answer points to exactly one page. The last sentence of one chunk is repeated at the start of the next, so an idea on the boundary isn't cut in half.

**Retrieval.** I wrote a small BM25 implementation instead of using a library. English words go through a stopword list and a rough stemmer that strips endings like "-s" and "-ing". Malayalam words are handled differently (see below). The five highest scoring chunks go to the model.

**Reading.** The model is XLM-RoBERTa fine-tuned on SQuAD 2.0. For every token in a passage it gives two scores, one for how likely the answer starts there and one for how likely it ends there. The answer is the start and end pair with the highest combined score, up to 30 tokens long.

SQuAD 2.0 includes questions that have no answer, and the model learned to point at the first token for those. That gives a "no answer" score to compare against. The tool only answers when the best span beats it. The score shown with each answer is the gap between the two, so higher means more confident.

## Malayalam support

Three things had to change to make Malayalam work.

**The model.** My first version used `roberta-base-squad2`, which only knows English. XLM-RoBERTa was pretrained on text in 100 languages, including Malayalam. It was only fine-tuned on English questions, but it still answered every Malayalam question I tried on the sample PDF. That includes correctly saying "not found" for a question the PDF doesn't cover.

**Search.** Malayalam attaches endings directly to words. കേരളം, കേരളത്തിൽ and കേരളത്തിന്റെ are all "Kerala", but word matching would treat them as three different words. So each Malayalam word is split into overlapping three-letter pieces, and the forms of one word end up sharing most of them. I also added a short list of Malayalam question words, like എന്താണ് and എത്ര, to ignore during search. When the question is in Malayalam, the "not found" message is in Malayalam too.

**Reading Malayalam PDFs.** This one took the most time to track down. PDFs store the shapes that get drawn, not the original text. In Malayalam, some vowel signs are drawn before the consonant they belong to, and several letters can merge into one shape. When I made the sample PDF by printing from Chrome, `pypdf` read the first word as "േകരളം" instead of "കേരളം", and some letters went missing completely. Poppler's `pdftotext` read the same file perfectly. That's why the tool uses poppler when it's available and prints a warning when it has to fall back to `pypdf` on Malayalam text.

## Design choices

**An extractive model instead of a generative one.** A generative model writes its own answer, which reads well but costs money per question or needs a large local model. It can also state things the document never said. An extractive model can only return text that's actually in the PDF, so every answer can be checked against its page. It's free and runs on an ordinary laptop CPU.

**One multilingual model for both languages.** The English-only model scored a bit higher on English questions, so using two models would get the best of both. I went with one to keep the setup simple. On a 47 page English test document, the multilingual model got the same answers on most questions, gained one and lost one. If you only need English, `--model deepset/roberta-base-squad2` switches back.

**BM25 for retrieval.** For one document with a few hundred chunks, BM25 is instant and needs nothing extra. It's also easy to debug, because `--show-context` shows exactly which chunks were picked and why. Its weakness is that it only matches text, not meaning.

**No vector database.** The index lives in memory and is rebuilt every time a PDF is loaded. Even a 47 page PDF indexes in under a second, so storing it wasn't worth the extra code.

**Gradio for the interface.** It gives a chat window and a file upload in about 100 lines of Python, without writing any HTML or JavaScript. The interface calls the same functions as the command line tool, so there's only one copy of the logic.

## Where it fails

**Asking in one language about something written in another.** The sample PDF mentions the Kochi Metro only on its Malayalam page: "കൊച്ചി മെട്രോ 2017-ൽ പ്രവർത്തനം തുടങ്ങി." Asked in Malayalam, the tool answers "2017" correctly. Asked in English, "When did Kochi Metro start?", it replies that it couldn't find an answer.

The model isn't the problem here. It never gets a chance. BM25 compares the actual characters in the question with the characters in the text. "Kochi" in English and "കൊച്ചി" in Malayalam have nothing in common, so not a single chunk gets a score above zero. With `--show-context` you can see the retrieved list is empty. That matters for real use in Kerala, where documents often mix both languages and people switch between them when they ask.

A multilingual embedding model would fix this. Models like `intfloat/multilingual-e5-small` map a sentence to a vector based on meaning, so an English question and a Malayalam sentence about the same thing land close together. Combining that with BM25 would keep the exact matching for names and numbers.

**Questions worded differently from the text.** The same weakness shows up within one language. On an English ML study guide, "How do I make my model smaller?" found nothing, even though the guide covers this under quantization, pruning and distillation. None of those passages use the words in the question.

**Yes or no questions.** An extractive model can only return a piece of the text, so it can't answer "no" when "no" doesn't appear in the passage. Sometimes it finds a sentence that works as an answer anyway, like "None of the 8 beat supervised training". Often it just says "not found".

If I kept working on this, I would:

- add a multilingual embedding model next to BM25 so the language and wording of a question matter less
- build a small set of test questions in both languages, including some the PDF can't answer, to measure accuracy and tune the score threshold
- fine-tune the reader on Malayalam QA data, since right now it only works because of what XLM-RoBERTa picked up during pretraining

## Other limitations

Scanned PDFs have no text layer, so the tool stops with a message. Running them through OCR first fixes this. For Malayalam, Tesseract has a `mal` language pack.

Older Malayalam documents typed with ASCII fonts (like ML-TT Karthika) store English letters that only look like Malayalam on screen. No text extractor can read these correctly. They would need converting to Unicode first.

Tables and code blocks come out of the PDF as long strings with no sentence breaks. Answers from them still work, but the quoted sentence can be messy.

It handles one PDF at a time and doesn't remember earlier questions.
