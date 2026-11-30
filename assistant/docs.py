"""Text out of a file a guest sends: pdf, docx, xlsx, pptx and plain text-like files. Local libraries only, nothing is
sent anywhere. A file is data from a stranger: size, page, cell and unpacked-size limits keep one file from eating the machine."""

from __future__ import annotations

import html
import io
import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import PurePath

log = logging.getLogger("assistant.docs")

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_UNPACKED = 150 * 1024 * 1024  # docx / xlsx / pptx are zip archives: refuse a bomb
MAX_PAGES = 150
MAX_CHARS = 60_000
MAX_SHEET_ROWS = 400
MAX_SHEET_COLS = 40

TEXT_EXT = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".toml",
    ".py", ".js", ".ts", ".html", ".htm", ".css", ".sql", ".srt", ".vtt", ".tex", ".bat", ".ps1", ".sh", ".java",
    ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".php", ".rb", ".kt", ".swift",
}
KNOWN_EXT = {".pdf", ".docx", ".xlsx", ".pptx"} | TEXT_EXT
UNSUPPORTED_HINT = {
    ".doc": "Старый .doc не читаю: сохрани как .docx или PDF и пришли снова.",
    ".xls": "Старый .xls не читаю: сохрани как .xlsx или CSV и пришли снова.",
    ".ppt": "Старый .ppt не читаю: сохрани как .pptx или PDF и пришли снова.",
    ".rtf": "RTF не читаю: сохрани как .docx, PDF или txt и пришли снова.",
    ".odt": "ODT не читаю: сохрани как .docx, PDF или txt и пришли снова.",
}
SUPPORTED_TEXT = "PDF, Word (.docx), Excel (.xlsx), PowerPoint (.pptx) и обычные текстовые файлы (txt, md, csv, json, код и т. п.)"


class DocError(Exception):
    """The message is safe to show to the user."""


@dataclass
class Doc:
    name: str
    text: str
    kind: str = ""
    pages: int = 0
    truncated: bool = False


def _clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _check_zip(data: bytes) -> zipfile.ZipFile:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = z.infolist()
    except (zipfile.BadZipFile, OSError):
        raise DocError("Файл повреждён или это не тот формат, открыть не получилось.") from None
    if len(infos) > 5000 or sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise DocError("Файл слишком большой внутри (в распакованном виде), такой не открываю.")
    return z


def kind_of(filename: str, mime: str = "") -> str:
    ext = PurePath(filename or "").suffix.lower()
    if ext in UNSUPPORTED_HINT:
        raise DocError(UNSUPPORTED_HINT[ext])
    if ext in (".pdf", ".docx", ".xlsx", ".pptx"):
        return ext[1:]
    if ext in TEXT_EXT or (mime or "").startswith("text/") or mime in ("application/json", "application/xml"):
        return "text"
    if mime == "application/pdf":
        return "pdf"
    raise DocError(f"Такой файл не читаю. Понимаю: {SUPPORTED_TEXT}.")


def _decode_text(data: bytes) -> str:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise DocError("Это не текстовый файл (двоичные данные), читать нечего.")
    for enc in ("utf-8-sig", "utf-16", "cp1251"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("latin-1", errors="replace")


def _pdf(data: bytes) -> tuple[str, int, bool]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocError("PDF закрыт паролем, прочитать не могу.")
        total, parts, truncated = len(reader.pages), [], False
        used = 0
        for i, page in enumerate(reader.pages):
            if i >= MAX_PAGES or used > MAX_CHARS:
                truncated = True
                break
            try:
                t = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page must not lose the others
                t = ""
            parts.append(t)
            used += len(t)
    except DocError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError, RecursionError, TypeError):
        raise DocError("PDF повреждён, открыть не получилось.") from None
    return "\n\n".join(parts), total, truncated


def _docx(data: bytes) -> str:
    _check_zip(data)
    from docx import Document
    try:
        doc = Document(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        raise DocError("Word-файл повреждён, открыть не получилось.") from None
    out: list[str] = []
    for block in doc.iter_inner_content():
        if hasattr(block, "rows"):  # a table
            for row in block.rows:
                cells = []
                for c in row.cells:
                    t = c.text.strip().replace("\n", " ")
                    if t and (not cells or cells[-1] != t):  # merged cells repeat their text
                        cells.append(t)
                if cells:
                    out.append(" | ".join(cells))
        elif block.text.strip():
            out.append(block.text.strip())
        if sum(map(len, out)) > MAX_CHARS * 2:
            break
    return "\n".join(out)


def _xlsx(data: bytes) -> str:
    _check_zip(data)
    from openpyxl import load_workbook
    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception:  # noqa: BLE001
        raise DocError("Excel-файл повреждён, открыть не получилось.") from None
    out: list[str] = []
    try:
        for ws in wb.worksheets[:12]:
            out.append(f"Лист «{ws.title}»:")
            for r, row in enumerate(ws.iter_rows(values_only=True)):
                if r >= MAX_SHEET_ROWS:
                    out.append("… (дальше строки не читаю)")
                    break
                vals = ["" if v is None else (f"{v:g}" if isinstance(v, float) else str(v)) for v in row[:MAX_SHEET_COLS]]
                while vals and not vals[-1]:
                    vals.pop()
                if vals:
                    out.append(" | ".join(vals))
            if sum(map(len, out)) > MAX_CHARS * 2:
                break
    finally:
        wb.close()
    return "\n".join(out)


def _pptx(data: bytes) -> str:
    z = _check_zip(data)
    names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                   key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[-1]).group(1)))
    out: list[str] = []
    for i, n in enumerate(names[:MAX_PAGES], 1):
        xml = z.read(n).decode("utf-8", errors="replace")
        paras = re.findall(r"<a:p>(.*?)</a:p>", xml, re.DOTALL) or re.findall(r"<a:p[ >].*?</a:p>", xml, re.DOTALL)
        lines = ["".join(re.findall(r"<a:t[^>]*>(.*?)</a:t>", p, re.DOTALL)) for p in paras]
        lines = [html.unescape(ln).strip() for ln in lines]
        body = "\n".join(ln for ln in lines if ln)
        if body:
            out.append(f"Слайд {i}:\n{body}")
    return "\n\n".join(out)


def extract(data: bytes, filename: str, mime: str = "") -> Doc:
    """Plain text of a file. Blocking and CPU-bound: call it through asyncio.to_thread."""
    if len(data) > MAX_FILE_BYTES:
        raise DocError("Файл больше 15 МБ, такой не беру.")
    kind = kind_of(filename, mime)
    pages, truncated = 0, False
    if kind == "pdf":
        text, pages, truncated = _pdf(data)
    elif kind == "docx":
        text = _docx(data)
    elif kind == "xlsx":
        text = _xlsx(data)
    elif kind == "pptx":
        text = _pptx(data)
    else:
        text = _decode_text(data)
        if PurePath(filename or "").suffix.lower() in (".html", ".htm"):
            from assistant import webpage
            text = webpage.html_to_text(text)[1]
    text = _clean(text)
    if not text:
        if kind == "pdf":
            raise DocError("В этом PDF нет текста — похоже, это скан или картинки. Читать сканы я пока не умею: пришли текстом или фото страницы.")
        raise DocError("В файле не нашлось текста.")
    if len(text) > MAX_CHARS:
        text, truncated = text[:MAX_CHARS], True
    return Doc(PurePath(filename or "файл").name, text, kind, pages, truncated)
