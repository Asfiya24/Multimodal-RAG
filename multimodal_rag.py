"""Ask questions about a PDF using both its text and its images.

Text is searched with an OpenAI embedding model and images with CLIP. The best
matches of each are sent to a vision model, which answers with page citations.

    rag = MultimodalRAG("multimodal_sample.pdf")
    print(rag.ask("What does the chart on page 1 show?"))
"""

import base64
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pymupdf
import torch
from dotenv import find_dotenv, load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

CHAT_MODEL = "openai:gpt-4.1"
TEXT_MODEL = "text-embedding-3-small"
CLIP_NAME = "openai/clip-vit-base-patch32"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MIN_IMAGE_PX = 100    # skip embedded images smaller than this (icons, logos)
MIN_CHART_PT = 100    # skip drawings smaller than this (underlines, small shapes)
MAX_IMAGE_PX = 1024   # longest side of the images sent to the chat model
CLIP_BATCH = 16

INDEX_DIR = ".multimodal_index"
INDEX_VERSION = 2     # raise this when a code change makes saved indexes outdated

NOT_FOUND = "I couldn't find that in the document."
SYSTEM_PROMPT = f"""You answer questions about a PDF document.
- Use only the text excerpts and images supplied with the question, not outside knowledge.
- Cite the page for each fact, like this: (page 3).
- Some supplied excerpts or images may be irrelevant. Ignore those.
- If the supplied material does not contain the answer, reply: "{NOT_FOUND}\""""


def check_api_key():
    """Load .env and stop with a clear message if the OpenAI key is missing."""
    load_dotenv(find_dotenv(usecwd=True))
    if os.getenv("OPENAI_API_KEY", "").strip() in ("", "your-key"):
        message = (
            "OPENAI_API_KEY is not set. Create a file named .env next to the "
            "notebook containing the line: OPENAI_API_KEY=your-key "
            "(with your real key), then restart the notebook."
        )
        if Path(".env.txt").exists():  # Notepad adds .txt, which Windows hides
            message += " Your file is named .env.txt: rename it to .env"
        raise RuntimeError(message)


class ClipEmbedder:
    """CLIP embeddings, which place text and images in the same space."""

    def __init__(self, name=CLIP_NAME):
        self.model = CLIPModel.from_pretrained(name).eval()
        self.processor = CLIPProcessor.from_pretrained(name, use_fast=False)

    @staticmethod
    def _normalize(features):
        return (features / features.norm(dim=-1, keepdim=True)).tolist()

    def embed_images(self, images):
        # CLIP crops images to a square. Add a white border first, so the sides of
        # wide or tall charts are kept.
        images = [
            ImageOps.pad(image, (max(image.size),) * 2, color="white") for image in images
        ]
        vectors = []
        for start in range(0, len(images), CLIP_BATCH):
            batch = images[start:start + CLIP_BATCH]
            inputs = self.processor(images=batch, return_tensors="pt")
            with torch.no_grad():
                vectors += self._normalize(self.model.get_image_features(**inputs))
        return vectors

    def embed_query(self, text):
        # CLIP reads at most 77 tokens: fine for questions, too short for passages
        inputs = self.processor(
            text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        with torch.no_grad():
            return self._normalize(self.model.get_text_features(**inputs))[0]


# ---------------------------------------------------------------- reading the PDF

def find_tessdata():
    """Return the folder with the OCR language files, or None if OCR is unavailable."""
    try:
        return pymupdf.get_tessdata() or None
    except RuntimeError:
        pass
    # Tesseract's Windows installer does not add itself to PATH, so check where it installs
    for variable, folder in [("ProgramFiles", "Tesseract-OCR"),
                             ("LOCALAPPDATA", "Programs/Tesseract-OCR")]:
        tessdata = Path(os.getenv(variable, "")) / folder / "tessdata"
        if os.getenv(variable) and tessdata.is_dir():
            return str(tessdata)
    return None


def find_drawn_charts(page):
    """Return the areas of a page that hold charts drawn as vector graphics."""
    areas = []
    # The tolerance groups separate bars and lines into one chart
    for area in page.cluster_drawings(x_tolerance=40, y_tolerance=40):
        if area.width < MIN_CHART_PT or area.height < MIN_CHART_PT:
            continue
        area = area + (-30, -30, 30, 30)
        # Grow the area to include any title or label it touches
        for block in page.get_text("blocks"):
            block_area = pymupdf.Rect(block[:4])
            if area.intersects(block_area):
                area = area | block_area
        areas.append(area & page.rect)
    return areas


def read_pdf(pdf_path, tessdata=None):
    """Return (text_docs, image_docs, images), where images maps image_id to a PIL image."""
    text_docs, image_docs, images = [], [], {}
    unread_pages = []
    seen_xrefs = set()  # images already stored, so repeated ones are added once
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    def add_image(image, image_id, page_number):
        image.thumbnail((MAX_IMAGE_PX, MAX_IMAGE_PX))  # only ever shrinks
        images[image_id] = image
        image_docs.append(Document(
            page_content=f"[Image: {image_id}]",
            metadata={"page": page_number, "type": "image", "image_id": image_id},
        ))

    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"{pdf_path} is password protected. Save a copy without the password.")

        for page_number, page in enumerate(pdf, start=1):
            embedded_images = page.get_images(full=True)

            text = page.get_text()
            if not text.strip() and embedded_images:  # probably a scanned page
                if tessdata:
                    try:
                        ocr = page.get_textpage_ocr(dpi=300, full=True, tessdata=tessdata)
                        text = page.get_text(textpage=ocr)
                    except Exception as e:
                        print(f"OCR failed on page {page_number}: {e}")
                else:
                    unread_pages.append(page_number)
            if text.strip():
                text_docs += splitter.split_documents([
                    Document(page_content=text, metadata={"page": page_number, "type": "text"})
                ])

            for index, info in enumerate(embedded_images):
                xref, width, height = info[0], info[2], info[3]
                if xref in seen_xrefs or width < MIN_IMAGE_PX or height < MIN_IMAGE_PX:
                    continue
                seen_xrefs.add(xref)
                try:
                    data = pdf.extract_image(xref)["image"]
                    image = Image.open(io.BytesIO(data)).convert("RGB")
                    add_image(image, f"page_{page_number}_img_{index}", page_number)
                except Exception as e:
                    print(f"Skipped image {index} on page {page_number}: {e}")

            # Charts drawn as vector graphics do not appear in get_images()
            for index, area in enumerate(find_drawn_charts(page)):
                try:
                    pix = page.get_pixmap(clip=area, dpi=150)
                    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    add_image(image, f"page_{page_number}_chart_{index}", page_number)
                except Exception as e:
                    print(f"Skipped chart {index} on page {page_number}: {e}")

    if unread_pages:
        print(
            f"Pages {unread_pages} look scanned and their text was not read, because "
            "the Tesseract language files were not found. Install Tesseract, or set "
            "TESSDATA_PREFIX to its tessdata folder, then run this again."
        )
    return text_docs, image_docs, images


# ---------------------------------------------------------------- the pipeline

def best_matches(docs, vectors, query_vector, k):
    """Return the k docs most similar to the query. All vectors have length 1."""
    # Plain NumPy instead of FAISS: the results are the same for one PDF, and on
    # macOS the faiss-cpu and torch packages crash when used together.
    scores = vectors @ np.asarray(query_vector, dtype=np.float32)
    return [docs[i] for i in np.argsort(-scores)[:k]]


class MultimodalRAG:
    """Index one PDF and answer questions about it.

    The index is saved in INDEX_DIR next to the PDF and reused until the PDF or
    the settings above change. Pass rebuild=True to ignore a saved index.
    """

    def __init__(self, pdf_path, rebuild=False):
        check_api_key()
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")

        self.llm = init_chat_model(CHAT_MODEL)
        self.text_embedder = OpenAIEmbeddings(model=TEXT_MODEL)
        self.clip = ClipEmbedder()
        self.tessdata = find_tessdata()
        self.folder = self.pdf_path.parent / INDEX_DIR / self._index_key()

        # The manifest is written last, so its presence means the index is complete
        if not rebuild and (self.folder / "manifest.json").is_file():
            self._load()
            print(f"Loaded saved index: {self._summary()}")
        else:
            self._build()
            self._save()
            print(f"Built index: {self._summary()}")

    def _index_key(self):
        settings = [INDEX_VERSION, TEXT_MODEL, CLIP_NAME, CHUNK_SIZE, CHUNK_OVERLAP,
                    MIN_IMAGE_PX, MIN_CHART_PT, MAX_IMAGE_PX, bool(self.tessdata)]
        digest = hashlib.sha256(self.pdf_path.read_bytes())
        digest.update(json.dumps(settings).encode())
        return digest.hexdigest()[:16]

    def _summary(self):
        return f"{len(self.text_docs)} text chunks, {len(self.image_docs)} images"

    def _build(self):
        self.text_docs, self.image_docs, images = read_pdf(self.pdf_path, self.tessdata)
        if not self.text_docs and not self.image_docs:
            raise ValueError(f"No text or images found in {self.pdf_path}")

        self.images = {}  # image_id -> PNG bytes
        for image_id, image in images.items():
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            self.images[image_id] = buffer.getvalue()

        # Separate vectors, so text matches cannot crowd out the images
        texts = [d.page_content for d in self.text_docs]
        text_vectors = self.text_embedder.embed_documents(texts) if texts else []
        image_vectors = self.clip.embed_images(list(images.values()))
        self.text_vectors = np.array(text_vectors, dtype=np.float32)
        self.image_vectors = np.array(image_vectors, dtype=np.float32)

    def _save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        manifest = self.folder / "manifest.json"
        manifest.unlink(missing_ok=True)
        np.savez(self.folder / "vectors.npz", text=self.text_vectors, images=self.image_vectors)
        for image_id, data in self.images.items():
            (self.folder / f"{image_id}.png").write_bytes(data)
        manifest.write_text(json.dumps({
            "pdf": self.pdf_path.name,
            "text": [[d.page_content, d.metadata] for d in self.text_docs],
            "images": [[d.page_content, d.metadata] for d in self.image_docs],
        }), encoding="utf-8")

    def _load(self):
        saved = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        self.text_docs = [Document(page_content=t, metadata=m) for t, m in saved["text"]]
        self.image_docs = [Document(page_content=t, metadata=m) for t, m in saved["images"]]
        self.images = {
            d.metadata["image_id"]: (self.folder / f"{d.metadata['image_id']}.png").read_bytes()
            for d in self.image_docs
        }
        with np.load(self.folder / "vectors.npz") as vectors:
            self.text_vectors = vectors["text"]
            self.image_vectors = vectors["images"]

    def retrieve(self, query, k_text=4, k_images=2):
        """Search text and images separately and return the best of each."""
        results = []
        if self.text_docs and k_text:
            vector = self.text_embedder.embed_query(query)
            results += best_matches(self.text_docs, self.text_vectors, vector, k_text)
        if self.image_docs and k_images:
            vector = self.clip.embed_query(query)
            results += best_matches(self.image_docs, self.image_vectors, vector, k_images)
        return results

    def build_messages(self, query, docs):
        """Create the messages for the chat model from the retrieved text and images."""
        content = [{"type": "text", "text": f"Question: {query}"}]
        for doc in docs:
            page = doc.metadata["page"]
            if doc.metadata["type"] == "text":
                content.append({"type": "text", "text": f"[Text from page {page}]\n{doc.page_content}"})
            else:
                data = base64.b64encode(self.images[doc.metadata["image_id"]]).decode()
                content.append({"type": "text", "text": f"[Image from page {page}]"})
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{data}"},
                })
        return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=content)]

    def ask(self, query, k_text=4, k_images=2, show_sources=True):
        """Answer a question about the PDF."""
        docs = self.retrieve(query, k_text, k_images)
        answer = self.llm.invoke(self.build_messages(query, docs)).content
        if show_sources:
            print(f"Retrieved {len(docs)} items:")
            for doc in docs:
                preview = " ".join(doc.page_content.split())[:100]
                print(f"  - page {doc.metadata['page']} {doc.metadata['type']}: {preview}")
        return answer


def evaluate_retrieval(rag, questions, k_text=4, k_images=2):
    """Measure how often the right page is retrieved.

    questions is a list of (question, page) pairs, where page is the PDF page
    that holds the answer. Returns the share of questions that found their page.
    """
    hits = 0
    for question, page in questions:
        pages = [d.metadata["page"] for d in rag.retrieve(question, k_text, k_images)]
        hits += page in pages
        if page not in pages:
            print(f"MISS  expected page {page}, got {sorted(set(pages))}: {question}")
    print(f"Right page retrieved for {hits} of {len(questions)} questions")
    return hits / len(questions)
