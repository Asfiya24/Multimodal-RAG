# Multimodal PDF question answering

Ask questions about a PDF using both its text and its charts and images.

| File | Purpose |
|---|---|
| `multimodalopenai.ipynb` | The notebook you run |
| `multimodal_rag.py` | The code the notebook uses; keep it in the same folder |
| `requirements-multimodal.txt` | Tested package versions |
| `.env.example` | Template for your API key |
| `multimodal_sample.pdf` | One-page example |

## Set up on Windows

You need Python 3.12 (64-bit) and an OpenAI API key with credit on the account.

1. Copy this folder to the laptop's own disk, for example `C:\projects\multimodal`.
   Do not run it from a USB drive: the packages are large and will be slow there.
2. Open the folder in File Explorer, type `powershell` in the address bar and press Enter.
3. Run these one at a time:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements-multimodal.txt
   copy .env.example .env
   notepad .env
   ```

4. In Notepad, replace `your-key` with your real key, save and close.
   Never share the `.env` file.
5. Open the folder in VS Code (with the Python and Jupyter extensions), open
   `multimodalopenai.ipynb`, choose **Select Kernel > Python Environments > .venv**,
   then **Run All**. The first run also downloads the CLIP model.

## Use your own PDF

Put the PDF in this folder and change the file name in the notebook:

```python
rag = MultimodalRAG("my_report.pdf")
print(rag.ask("What were the total sales in 2024?"))
```

The index is saved in `.multimodal_index`, so the next run starts faster. It is
rebuilt automatically when the PDF changes. You can delete that folder at any time.

## Scanned PDFs

Scanned pages need Tesseract. Install the Windows version linked from
<https://tesseract-ocr.github.io/tessdoc/Installation.html> in its default location.
It is found automatically. Restart the notebook afterwards.

## Problems

| Message | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | Check that the file is named `.env`, not `.env.txt`, and is next to the notebook |
| `No module named ...` | The wrong kernel is selected; choose `.venv` |
| `py` is not recognized | Install Python 3.12 from python.org |
| `insufficient_quota` or error 429 | Add credit to your OpenAI account, or wait and retry |
| `DLL load failed` when importing torch | Install the Microsoft Visual C++ Redistributable (x64) |
