# pdfqa

A command line tool for asking questions about a PDF. It runs entirely on your own machine, with no API keys and no paid services.

It works in two steps. First, BM25 searches the PDF for the passages most related to your question. Then a small question answering model reads those passages and picks out the exact words that answer it, along with the page number. If the model doesn't think any passage contains the answer, the tool says so instead of guessing.

All the code is in `pdfqa.py`.

## Setup

You need Python 3.9 or newer. About 1 GB of disk space covers PyTorch and the model.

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

3. Install the requirements. This pulls the CPU-only build of PyTorch, which is much smaller than the default one.

   ```bash
   pip install -r requirements.txt
   ```

The first time you ask a question, the QA model (`deepset/roberta-base-squad2`, about 475 MB) downloads from Hugging Face and gets cached. Later runs load it from disk in a few seconds.

## Usage

Ask a single question:

```bash
python pdfqa.py path/to/file.pdf "What dataset did the authors use?"
```

Or leave out the question to ask several in a row. The model loads only once this way, so it's faster. Press Enter on an empty line to quit.

```bash
python pdfqa.py path/to/file.pdf
```

Example output, from a 47 page ML study guide:

```
Q> How much smaller is the INT8 model?
Answer: 3.95×  [p. 35]
From:   "The final ONNX INT8 model is 3.95× smaller and 3.6× faster at p50, 0.109 to 0.030 ms, losing at most 0.008 TPR."
Score:  7.64

Q> What is the capital of France?
I couldn't find an answer to that in the document.
```

Options:

| Option | What it does |
|---|---|
| `--show-context` | prints the passages BM25 retrieved, with page numbers and scores |
| `-k 8` | retrieves 8 passages instead of 5 |
| `--min-score -1` | makes the model more willing to answer (see "Where it fails") |
| `--no-model` | skips the QA model and returns the best matching sentences |
| `--model <name>` | uses a different Hugging Face QA model |
| `--chunk-words 120` | makes the chunks smaller |

## How it works

**Reading the PDF.** Text is pulled out page by page with `pypdf`. Lines that appear on more than half the pages are removed, since those are almost always headers and footers like "Page 3 of 47". Words split with a hyphen at the end of a line are joined back together.

**Chunking.** Each page is split into chunks of roughly 180 words. A chunk is always made of full sentences and never runs past the end of a page. The last sentence of one chunk is repeated at the start of the next, so an idea that sits on the boundary isn't cut in half.

**Retrieval.** I wrote a small BM25 implementation instead of using a library. It uses a stopword list and a rough stemmer that strips endings like "-s" and "-ing". The five highest scoring chunks are passed on.

**Reading.** The QA model is RoBERTa fine-tuned on SQuAD 2.0. For every token in a passage it gives two scores, one for how likely the answer starts there and one for how likely it ends there. The best answer is the start and end pair with the highest combined score, limited to 30 tokens.

SQuAD 2.0 also includes questions that have no answer in the passage, and the model learned to point at the first token for those. That gives a "no answer" score to compare against. The tool only answers when the best span beats the "no answer" score. The `Score` line in the output is the gap between the two, so a higher number means the model is more confident.

## Design choices

**An extractive model instead of a generative one.** A generative model like GPT or Claude writes its own answer, which reads well but costs money per question and can state things the document never said. An extractive model can only return text that's actually in the PDF, so every answer can be checked against the page it cites. It's free and runs on a laptop CPU, taking about a second per question once loaded.

**This particular model.** `roberta-base-squad2` is a common, well-tested choice that fits on a CPU. Its training on unanswerable questions mattered most to me. Without that, the reader would always return something, even for questions the PDF doesn't cover.

**BM25 for retrieval.** For one document with a few hundred chunks, BM25 is instant and needs nothing extra. It's also easy to debug, because `--show-context` shows exactly which chunks were picked and why. Its weakness is that it only matches words, not meaning.

**No vector database.** The index lives in memory and is rebuilt on every run. A 47 page PDF takes well under a second to index, so storing it wasn't worth the extra code.

**Page-bounded chunks.** Chunks stop at page boundaries so each answer points to exactly one page.

**A fallback with no model.** `--no-model` lets someone try the tool before downloading anything. Comparing it with the full version also shows how much the reader adds. With `--no-model`, asking about something the PDF doesn't cover still returns loosely related sentences. With the model, the same question correctly gets "not found".

## Where it fails

**Yes or no questions.** I asked "Did semi-supervised learning beat supervised learning?" The guide answers this directly on page 36: "None of the 8 beat supervised training". BM25 ranked that page first, so retrieval did its job. The tool still replied that it couldn't find an answer.

The reason is that an extractive model can only return a piece of the text. The real answer is "no", and that word doesn't appear in the passage. The model did find the right sentence, but scored it at -0.77, just below its "no answer" score, so the tool held back. Questions that need several pieces of text put together, like "What are the steps of the training loop?", fail the same way. The answer is a list spread over many lines, and the model can only return one short span.

Lowering the threshold with `--min-score -1` fixes this question, but at a cost. Here are the model's best guesses for two questions the tool currently gets right by refusing:

| Question | Best span the model found | Score |
|---|---|---|
| Did semi-supervised learning beat supervised learning? | "None of the 8 beat supervised training" (correct) | -0.77 |
| What is the bias-variance tradeoff? (not in the PDF) | "confidencebased selection bias" (wrong) | -2.02 |
| How do I shrink my model? | "a minimal reproduction" (wrong) | -3.27 |

On this PDF, -1 sits between the right answer and the wrong ones, but that's three examples from one document. A proper threshold would need a labelled set of questions to tune it on.

**Questions worded differently from the text.** "How do I shrink my model?" also shows a retrieval problem. The guide covers this under quantization, pruning and distillation, but never uses the word "shrink". So BM25 ranked a debugging tip ("Shrink to a minimal reproduction") above the real answer. Asking "How do I make my model smaller?" instead returns "pruning, distillation" from page 25, which is correct. Same question, different words, different result.

If I kept working on this, I would:

- add embedding-based retrieval alongside BM25, so the wording of a question matters less
- try a generative reader for yes/no and list questions, and keep the extractive one for facts and numbers
- write 30 to 50 test questions with known answers, including some the PDF can't answer, to measure accuracy and pick a threshold properly

## Other limitations

Scanned PDFs have no text layer, so the tool stops with a message. Running them through OCR first (for example with `ocrmypdf`) fixes this.

Tables and code blocks come out of `pypdf` as long strings with no sentence breaks. Answers from them still work, but the "From" line can be messy.

PDFs with two columns can come out with the columns mixed together, depending on how the file was made.

It handles one PDF at a time and doesn't remember earlier questions.
