"""
pdfqa - ask questions about a PDF.

Works in two steps. BM25 finds the chunks of the PDF that best match the
question (retriever), then a small extractive QA model picks the exact span
of text that answers it (reader). Everything runs locally on the CPU.

Works with English and Malayalam PDFs.

    python pdfqa.py paper.pdf "What dataset was used?"
    python pdfqa.py paper.pdf          (interactive)
"""

import argparse
import math
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass

from pypdf import PdfReader


NOT_FOUND = "I couldn't find an answer to that in the document."
NOT_FOUND_ML = "ഈ ചോദ്യത്തിനുള്ള ഉത്തരം ഡോക്യുമെന്റിൽ കണ്ടെത്താനായില്ല."
DEFAULT_MODEL = "deepset/xlm-roberta-base-squad2"

STOPWORDS = set("""
a an and are as at be been but by can could did do does for from had has have how
i if in into is it its may might of on or our so such than that the their them then
there these they this those to was we were what when where which while who whom why
will with would you your about also not no
""".split())

# common Malayalam question and filler words
STOPWORDS_ML = set("""
എന്ത് എന്താണ് എന്തൊക്കെ ഏത് ഏതാണ് ഏതൊക്കെ ആര് ആരാണ് എവിടെ എവിടെയാണ് എപ്പോൾ
എപ്പോഴാണ് എത്ര എങ്ങനെ എന്തുകൊണ്ട് ആണ് ഒരു ഈ ആ ഉണ്ട് ആയിരുന്നു
""".split())

MALAYALAM = "ഀ-ൿ"
SENTENCE_END = re.compile(rf"(?<=[.!?])\s+(?=[A-Z0-9(\"'{MALAYALAM}])")
# \w alone would split Malayalam words at vowel signs, so the block is listed
# explicitly. U+200C/U+200D (zero width joiners) show up inside some words.
WORD = re.compile(rf"[\w{MALAYALAM}‌‍]+")
IS_MALAYALAM = re.compile(rf"[{MALAYALAM}]")


@dataclass
class Chunk:
    id: int
    page: int
    text: str


# ---------- reading the pdf ----------

def normalise_line(line):
    # so that "Page 3 of 47" and "Page 4 of 47" look the same
    return re.sub(r"\d+", "#", line.strip().lower())


def extract_text(path):
    # pypdf gets Malayalam wrong on many PDFs. It returns glyphs in the order
    # they're drawn, so vowel signs like "േ" end up before their consonant and
    # some conjuncts disappear. Poppler's pdftotext handles this properly, so
    # use it when it's installed and fall back to pypdf otherwise.
    if shutil.which("pdftotext"):
        result = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            pages = result.stdout.split("\f")   # form feed between pages
            if pages and not pages[-1].strip():
                pages = pages[:-1]
            return pages, "pdftotext"

    reader = PdfReader(path)
    return [page.extract_text() or "" for page in reader.pages], "pypdf"


def read_pages(path):
    raw_pages, extractor = extract_text(path)
    # NFKC turns ligatures like "ﬃ" back into plain letters
    raw_pages = [unicodedata.normalize("NFKC", text) for text in raw_pages]

    if extractor == "pypdf" and any(IS_MALAYALAM.search(t) for t in raw_pages):
        print("Warning: Malayalam text found but pdftotext isn't installed. "
              "The extracted text may be garbled. Install poppler-utils for better results.",
              file=sys.stderr)

    # Headers and footers show up on almost every page and just add noise to
    # the index. Anything that repeats on more than half the pages gets dropped.
    line_counts = Counter()
    for text in raw_pages:
        unique_lines = {normalise_line(l) for l in text.splitlines() if l.strip()}
        line_counts.update(unique_lines)

    repeated = set()
    if len(raw_pages) >= 4:
        repeated = {l for l, n in line_counts.items() if n > len(raw_pages) / 2}

    pages = []
    for text in raw_pages:
        kept = [l for l in text.splitlines() if normalise_line(l) not in repeated]
        text = "\n".join(kept)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # join hyphenated words
        text = re.sub(r"\s+", " ", text).strip()
        pages.append(text)
    return pages


def make_chunks(pages, max_words=180):
    # Chunks are built from whole sentences and never span two pages, so each
    # chunk can be cited with a single page number. The last sentence of a
    # chunk is repeated at the start of the next one.
    chunks = []
    for page_no, text in enumerate(pages, start=1):
        if not text:
            continue

        sentences = [s for s in SENTENCE_END.split(text) if s.strip()]
        current = []
        count = 0
        for sent in sentences:
            n = len(sent.split())
            if current and count + n > max_words:
                chunks.append(Chunk(len(chunks), page_no, " ".join(current)))
                current = current[-1:]
                count = len(current[0].split())
            current.append(sent)
            count += n

        if current:
            chunks.append(Chunk(len(chunks), page_no, " ".join(current)))
    return chunks


# ---------- retrieval ----------

def stem(word):
    # very rough, just enough so "models" matches "model" etc.
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[:-len(suffix)]
            return base + "y" if suffix == "ies" else base
    return word


def malayalam_grams(word, n=3):
    # Malayalam adds case endings straight onto the word: കേരളം, കേരളത്തിൽ,
    # കേരളത്തിന്റെ are all "Kerala". Matching whole words would treat them as
    # different terms, so Malayalam words are indexed as overlapping 3-character
    # pieces instead. Forms of the same word share most of their pieces.
    word = f"<{word}>"
    if len(word) <= n:
        return [word]
    return [word[i:i + n] for i in range(len(word) - n + 1)]


def tokenize(text):
    tokens = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS or word in STOPWORDS_ML:
            continue
        if IS_MALAYALAM.search(word):
            tokens.extend(malayalam_grams(word))
        else:
            tokens.append(stem(word))
    return tokens


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(d)) for d in docs]
        self.doc_lens = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = sum(self.doc_lens) / len(self.doc_lens) if docs else 0

        doc_freq = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())

        n = len(docs)
        self.idf = {}
        for term, df in doc_freq.items():
            self.idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score_all(self, query):
        query_terms = tokenize(query)
        scores = []
        for tf, length in zip(self.term_freqs, self.doc_lens):
            score = 0.0
            for term in query_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf[term] * f * (self.k1 + 1) / norm
            scores.append(score)
        return scores


class PdfIndex:
    def __init__(self, path, max_words=180):
        self.chunks = make_chunks(read_pages(path), max_words)
        if not self.chunks:
            sys.exit(f"No text found in {path}. If it's a scanned PDF, run OCR on it first.")
        self.bm25 = BM25([c.text for c in self.chunks])

    def search(self, query, k=5):
        scores = self.bm25.score_all(query)
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, score) for chunk, score in ranked[:k] if score > 0]


# ---------- answering ----------

@dataclass
class Answer:
    text: str
    chunk: Chunk
    start: int      # character positions of the answer inside chunk.text
    end: int
    score: float    # how much the model prefers this span over "no answer"


class Reader:
    """Extractive QA model. Given a question and a passage, it scores every
    possible start and end token and returns the best span, or nothing if it
    thinks the passage doesn't contain the answer."""

    def __init__(self, model_name=DEFAULT_MODEL):
        # imported here so --no-model works without loading torch
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()

    def find_answer(self, question, chunks, max_answer_tokens=30, candidates=20):
        # Long chunks are split into overlapping windows of 384 tokens. Each
        # window remembers which chunk it came from.
        encoded = self.tokenizer(
            [question] * len(chunks),
            [c.text for c in chunks],
            truncation="only_second",
            max_length=384,
            stride=128,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        window_to_chunk = encoded.pop("overflow_to_sample_mapping")
        offsets = encoded.pop("offset_mapping")

        with self.torch.no_grad():
            output = self.model(**encoded)

        best = None
        for w in range(len(window_to_chunk)):
            start_logits = output.start_logits[w]
            end_logits = output.end_logits[w]

            # sequence id 1 marks the passage tokens (0 is the question)
            passage = [i for i, s in enumerate(encoded.sequence_ids(w)) if s == 1]

            # The model was trained on SQuAD 2.0, where some questions have no
            # answer. For those it points at the first token, so this is the
            # score it gives to "there is no answer here".
            no_answer = (start_logits[0] + end_logits[0]).item()

            # Only look at the most likely start and end positions instead of
            # every pair.
            starts = sorted(passage, key=lambda i: start_logits[i].item())[-candidates:]
            ends = sorted(passage, key=lambda i: end_logits[i].item())[-candidates:]

            for s in starts:
                for e in ends:
                    if e < s or e - s + 1 > max_answer_tokens:
                        continue
                    score = (start_logits[s] + end_logits[e]).item() - no_answer
                    if best is None or score > best.score:
                        chunk = chunks[window_to_chunk[w].item()]
                        char_start = offsets[w][s][0].item()
                        char_end = offsets[w][e][1].item()
                        text = chunk.text[char_start:char_end].strip(" .,;:-")
                        best = Answer(text,
                                      chunk, char_start, char_end, score)
        return best


def sentence_around(text, start, end):
    # widen the answer span out to the sentence it sits in
    left = max(text.rfind(". ", 0, start), text.rfind("? ", 0, start), text.rfind("! ", 0, start))
    left = 0 if left == -1 else left + 2
    right_candidates = [i for i in (text.find(". ", end), text.find("? ", end), text.find("! ", end)) if i != -1]
    right = min(right_candidates) + 1 if right_candidates else len(text)
    sentence = text[left:right].strip()
    words = sentence.split()
    if len(words) > 60:
        sentence = " ".join(words[:60]) + " ..."
    return sentence


def not_found(question):
    # reply in the same language as the question
    return NOT_FOUND_ML if IS_MALAYALAM.search(question) else NOT_FOUND


def pick_sentences(question, hits, how_many=3):
    # Fallback that needs no model. Picks the sentences from the retrieved
    # chunks that share the most words with the question. Fine for "where does
    # it talk about X", but it has no way to tell that an answer is missing.
    query_terms = set(tokenize(question))
    candidates = []
    for rank, (chunk, _) in enumerate(hits):
        for sent in SENTENCE_END.split(chunk.text):
            overlap = len(query_terms & set(tokenize(sent)))
            if overlap > 0:
                candidates.append((overlap, -rank, sent.strip(), chunk.page))

    if not candidates:
        return not_found(question)

    candidates.sort(reverse=True)
    lines = []
    seen = set()
    for _, _, sent, page in candidates:
        if sent in seen:
            continue
        seen.add(sent)
        words = sent.split()
        if len(words) > 60:
            # tables and code tend to come out as one huge "sentence"
            sent = " ".join(words[:60]) + " ..."
        lines.append(f"- {sent} [p. {page}]")
        if len(lines) == how_many:
            break
    return "\n".join(lines)


def answer(index, reader, question, k, min_score, show_context):
    hits = index.search(question, k)
    output = []

    if show_context:
        output.append("Retrieved:")
        for chunk, score in hits:
            output.append(f"  [p. {chunk.page}, bm25 {score:.2f}] {chunk.text[:160]}...")
        output.append("")

    if not hits:
        # no chunk shares a single word with the question
        output.append(not_found(question))
    elif reader is None:
        output.append(pick_sentences(question, hits))
    else:
        best = reader.find_answer(question, [chunk for chunk, _ in hits])
        if best is None or best.score <= min_score or not best.text:
            output.append(not_found(question))
        else:
            output.append(f"Answer: {best.text}  [p. {best.chunk.page}]")
            output.append(f"From:   \"{sentence_around(best.chunk.text, best.start, best.end)}\"")
            output.append(f"Score:  {best.score:.2f}")

    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description="Ask questions about a PDF.")
    parser.add_argument("pdf", help="path to the PDF")
    parser.add_argument("question", nargs="?", help="leave out for interactive mode")
    parser.add_argument("-k", type=int, default=5, help="chunks to retrieve (default 5)")
    parser.add_argument("--chunk-words", type=int, default=180, help="rough chunk size in words")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face QA model to use")
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="how sure the model must be before answering (default 0)")
    parser.add_argument("--no-model", action="store_true",
                        help="skip the QA model and return matching sentences")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    args = parser.parse_args()

    index = PdfIndex(args.pdf, args.chunk_words)
    print(f"Indexed {len(index.chunks)} chunks from {args.pdf}", file=sys.stderr)

    reader = None
    if not args.no_model:
        print(f"Loading {args.model} ...", file=sys.stderr)
        reader = Reader(args.model)

    def ask(question):
        print(answer(index, reader, question, args.k, args.min_score, args.show_context))

    if args.question:
        ask(args.question)
        return

    print("Type a question, or press Enter on an empty line to quit.", file=sys.stderr)
    while True:
        try:
            question = input("\nQ> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in ("", "exit", "quit"):
            break
        ask(question)


if __name__ == "__main__":
    main()
