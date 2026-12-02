"""Чтение сайта https://mrmt.online: новости, страницы, расписание."""
import io
import re
import time
from urllib.parse import unquote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://mrmt.online"
SCHEDULE_URL = BASE + "/studentu/raspisanie.html"
NEWS_URL = BASE + "/news.html"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MrmtBot/1.0)"}

_cache = {}


def _get(url, ttl=600, binary=False):
    key = (url, binary)
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    r = requests.get(url, headers=HEADERS, timeout=25)
    r.raise_for_status()
    if binary:
        data = r.content
    else:
        r.encoding = "utf-8"
        data = r.text
    _cache[key] = (now, data)
    return data


def _soup(url, ttl=600):
    return BeautifulSoup(_get(url, ttl), "html.parser")


# ---------------------------------------------------------------- новости

def get_news(count=5, page=0):
    """Возвращает список новостей: [{title, date, summary, url}]."""
    url = NEWS_URL if page == 0 else f"{NEWS_URL}?start={5 * page}"
    soup = _soup(url, ttl=300)
    items, seen = [], set()
    for a in soup.find_all("a", string=re.compile(r"^\s*Подробнее")):
        href = urljoin(BASE, a.get("href", ""))
        if href in seen:
            continue
        box = a.find_parent(lambda t: t.name in ("div", "article", "li") and t.find(["h2", "h3"]))
        if not box:
            continue
        title = box.find(["h2", "h3"]).get_text(" ", strip=True)
        text = box.get_text(" ", strip=True)
        m = re.search(r"Опубликовано:\s*(\d{1,2}\s+\w+\s+\d{4})", text)
        date = m.group(1) if m else ""
        summary = text
        if m:
            summary = text[m.end():]
        summary = re.split(r"Подробнее", summary)[0].strip()
        seen.add(href)
        items.append({"title": title, "date": date, "summary": summary[:400], "url": href})
    return items[:count]


# ---------------------------------------------------------------- страницы

def read_page(url, limit=6000):
    """Текст любой страницы mrmt.online + найденные файлы."""
    url = urljoin(BASE + "/", url)
    host = urlparse(url).netloc
    if host not in ("mrmt.online", "www.mrmt.online"):
        return "Можно читать только страницы сайта mrmt.online."
    soup = _soup(url)
    for t in soup(["script", "style", "nav", "header", "footer", "form"]):
        t.decompose()
    main = (
        soup.select_one("[itemprop=articleBody]")
        or soup.select_one(".item-page")
        or soup.select_one("#content")
        or soup.select_one("main")
        or soup.body
    )
    text = re.sub(r"\n\s*\n+", "\n", main.get_text("\n", strip=True))
    files = []
    for a in main.find_all("a", href=True):
        if re.search(r"\.(pdf|xlsx?|docx?|zip)$", a["href"], re.I):
            files.append(f"{a.get_text(' ', strip=True) or 'файл'}: {urljoin(BASE, a['href'])}")
    out = f"Страница: {url}\n\n{text[:limit]}"
    if files:
        out += "\n\nФайлы на странице:\n" + "\n".join(files[:20])
    return out


# ---------------------------------------------------------------- расписание

def schedule_files():
    """Все файлы со страницы расписания: [(название, url)]."""
    soup = _soup(SCHEDULE_URL)
    res = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"\.(pdf|xlsx?)$", href, re.I):
            res.append((a.get_text(" ", strip=True) or href.rsplit("/", 1)[-1], urljoin(BASE, href)))
    return res


def _group_regex(group):
    g = group.strip().upper().replace("Ё", "Е")
    m = re.match(r"^(\D+?)[\s\-–—_]*(\d+)$", g)
    if not m:
        return re.compile(re.escape(g), re.I)
    letters, digits = m.groups()
    letters = re.sub(r"[\s\-–—_]", "", letters)
    return re.compile(re.escape(letters) + r"[\s\-–—_]*" + re.escape(digits), re.I)


def _sheet_group_text(ws, rx):
    """Вырезает из листа колонки выбранной группы вместе с днями/временем."""
    merged = list(ws.merged_cells.ranges)

    def width(cell):
        for mr in merged:
            if cell.coordinate in mr:
                return mr.max_col - mr.min_col + 1
        return 1

    hits = []
    for row in ws.iter_rows():
        for cell in row:
            if cell.value is not None and rx.search(str(cell.value)):
                hits.append(cell)
    if not hits:
        return None

    out = []
    for cell in hits[:2]:
        w = max(width(cell), 1)
        cols = list(range(cell.column, cell.column + w))
        head = str(cell.value).replace("\n", " ")
        out.append(f"== Лист «{ws.title}», группа {head} ==")
        last = {1: "", 2: ""}
        for r in range(1, ws.max_row + 1):
            for lc in (1, 2):
                v = ws.cell(row=r, column=lc).value
                if v not in (None, ""):
                    last[lc] = str(v).replace("\n", " ").strip()
            vals = []
            for c in cols:
                v = ws.cell(row=r, column=c).value
                if v not in (None, ""):
                    vals.append(str(v).replace("\n", " ").strip())
            if vals and r > cell.row:
                out.append(f"{last[1]} | {last[2]} | " + " / ".join(vals))
            if len(out) > 220:
                break
    return "\n".join(out)


def get_group_schedule(group):
    """Ищет группу во всех xlsx-расписаниях на странице расписания."""
    from openpyxl import load_workbook

    rx = _group_regex(group)
    files = [
        (n, u) for n, u in schedule_files()
        if u.lower().endswith(".xlsx") and "расписание" in unquote(u).lower()
    ]
    errors = []
    for name, url in files:
        try:
            wb = load_workbook(io.BytesIO(_get(url, ttl=900, binary=True)), data_only=True)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
            continue
        for ws in wb.worksheets:
            txt = _sheet_group_text(ws, rx)
            if txt:
                return f"Источник: {url}\n{txt}"
    msg = f"Группа «{group}» не найдена в файлах расписания."
    if errors:
        msg += " Ошибки чтения: " + "; ".join(errors)
    msg += "\nФайлы: " + "; ".join(f"{n}: {u}" for n, u in files)
    return msg


def bell_schedule():
    """Расписание звонков (pdf) — текст или ссылка."""
    link = None
    for name, url in schedule_files():
        if "звонк" in (name + unquote(url)).lower():
            link = url
            break
    if not link:
        return "Файл расписания звонков не найден. Страница: " + SCHEDULE_URL
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(_get(link, ttl=3600, binary=True)))
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if text:
            return f"Источник: {link}\n{text[:3000]}"
    except Exception:  # noqa: BLE001
        pass
    return f"Не удалось прочитать pdf, вот файл: {link}"
