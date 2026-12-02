"""Мрмт — ИИ-помощник студентов МРМТ (Telegram + Groq)."""
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

import mrmt_site as mrmt

TG_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GROQ_KEY = os.environ["GROQ_API_KEY"]
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_GROUP = os.environ.get("DEFAULT_GROUP", "")
NEWS_CHAT_IDS = [int(x) for x in os.environ.get("NEWS_CHAT_IDS", "").split(",") if x.strip()]
NEWS_CHECK_MINUTES = int(os.environ.get("NEWS_CHECK_MINUTES", "15"))
PORT = int(os.environ.get("PORT", "10000"))

TG = f"https://api.telegram.org/bot{TG_TOKEN}"
MSK = timezone(timedelta(hours=3))

HISTORY = defaultdict(list)      # chat_id -> последние сообщения
GROUPS = {}                      # chat_id -> учебная группа
PENDING_GROUP = set()            # чаты, где ждём название группы
SUBSCRIBERS = set(NEWS_CHAT_IDS)  # кому слать новости
BOT_USERNAME = ""
BOT_ID = 0

SYSTEM = """Ты — Мрмт, ИИ-помощник студентов Марийского радиомеханического техникума (сайт mrmt.online, Йошкар-Ола).
Говори по-русски, дружелюбно и по делу, без лишней воды. Можешь просто болтать на любые темы.
Когда вопрос про расписание, звонки, новости, документы, стипендию, общежитие, поступление, контакты и т.п. —
ОБЯЗАТЕЛЬНО используй инструменты и отвечай по данным сайта, ничего не выдумывай.
Если данных нет или не нашёл — честно скажи и дай ссылку на нужный раздел сайта.
Полезные разделы: расписание https://mrmt.online/studentu/raspisanie.html, новости https://mrmt.online/news.html,
локальные акты https://mrmt.online/studentu/lokalnye-akty.html, общежитие https://mrmt.online/studentu/obshchezhitie.html,
стипендии https://mrmt.online/aboutmrmt/stipendii-i-inye-vidy-materialnoj-podderzhki.html,
контакты https://mrmt.online/kontakty.html, отделения и учебная часть https://mrmt.online/kontakty/otdeleniya-i-uchebnaya-chast.html.
Пиши обычным текстом без markdown-разметки. Для расписания показывай дни и пары списком, коротко."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Последние новости техникума (заголовок, дата, краткое описание, ссылка).",
        "parameters": {"type": "object", "properties": {
            "count": {"type": "integer", "description": "сколько новостей, 1-5"}}}}},
    {"type": "function", "function": {
        "name": "read_page",
        "description": "Прочитать любую страницу сайта mrmt.online по URL (новость целиком, раздел, документы).",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "get_schedule",
        "description": "Расписание занятий учебной группы (например ЭТЭ-31) из файлов расписания на сайте.",
        "parameters": {"type": "object", "properties": {
            "group": {"type": "string", "description": "название группы, например ЭТЭ-31"}},
            "required": ["group"]}}},
    {"type": "function", "function": {
        "name": "get_bell_schedule",
        "description": "Расписание звонков.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "list_schedule_files",
        "description": "Список всех файлов расписания, графиков и звонков со ссылками.",
        "parameters": {"type": "object", "properties": {}}}},
]


def run_tool(name, args, chat_id):
    try:
        if name == "get_news":
            items = mrmt.get_news(min(int(args.get("count", 5)), 5))
            return "\n\n".join(
                f"{i['title']} ({i['date']})\n{i['summary']}\n{i['url']}" for i in items
            ) or "Новости не найдены."
        if name == "read_page":
            return mrmt.read_page(args["url"])
        if name == "get_schedule":
            return mrmt.get_group_schedule(args.get("group") or GROUPS.get(chat_id) or DEFAULT_GROUP)
        if name == "get_bell_schedule":
            return mrmt.bell_schedule()
        if name == "list_schedule_files":
            return "\n".join(f"{n}: {u}" for n, u in mrmt.schedule_files())
    except Exception as e:  # noqa: BLE001
        return f"Ошибка при обращении к сайту: {e}"
    return "Неизвестный инструмент."


# ---------------------------------------------------------------- Groq

MODELS = [GROQ_MODEL] + [m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b")
                         if m != GROQ_MODEL]


def groq_chat(messages, tools=None):
    last = ""
    for model in MODELS:
        body = {"model": model, "messages": messages, "temperature": 0.5, "max_tokens": 1500}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        for attempt in range(2):
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_KEY}"},
                json=body, timeout=60,
            )
            if r.status_code == 429 and attempt == 0:
                time.sleep(4)
                continue
            break
        if r.ok:
            return r.json()
        last = f"Groq {r.status_code} [{model}]: {r.text[:300]}"
        print(last, flush=True)
        if r.status_code in (401, 403):
            break  # неверный ключ — другие модели не помогут
        if r.status_code == 400 and tools:
            # модель могла сломать формат вызова инструмента — пробуем без инструментов
            body.pop("tools", None)
            body.pop("tool_choice", None)
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_KEY}"},
                json=body, timeout=60,
            )
            if r.ok:
                return r.json()
    raise RuntimeError(last or "Groq: нет ответа")


def ask_llm(chat_id, text):
    hist = HISTORY[chat_id]
    hist.append({"role": "user", "content": text})
    now = datetime.now(MSK).strftime("%A, %d.%m.%Y, %H:%M (МСК)")
    group = GROUPS.get(chat_id) or DEFAULT_GROUP
    system = SYSTEM + f"\nСейчас: {now}."
    if group:
        system += f"\nГруппа пользователя: {group} (если не указана другая)."
    messages = [{"role": "system", "content": system}] + hist[-12:]
    answer = "Не получилось ответить, попробуй ещё раз."
    try:
        for _ in range(5):
            msg = groq_chat(messages, TOOLS)["choices"][0]["message"]
            calls = msg.get("tool_calls")
            if not calls:
                answer = (msg.get("content") or answer).strip()
                break
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for c in calls:
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                res = run_tool(c["function"]["name"], args, chat_id)
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": res[:12000]})
    except Exception as e:  # noqa: BLE001
        print("llm error:", repr(e), flush=True)
        answer = f"Что-то пошло не так: {str(e)[:120] or type(e).__name__}. Попробуй чуть позже."
    hist.append({"role": "assistant", "content": answer})
    del hist[:-20]
    return answer


# ---------------------------------------------------------------- Telegram

def tg(method, **params):
    r = requests.post(f"{TG}/{method}", json=params, timeout=70)
    try:
        return r.json()
    except ValueError:
        return {}


def send(chat_id, text, reply_to=None):
    text = text or "…"
    for i in range(0, len(text), 4000):
        tg("sendMessage", chat_id=chat_id, text=text[i:i + 4000],
           reply_to_message_id=reply_to if i == 0 else None,
           disable_web_page_preview=True)


HELP = (
    "Я Мрмт — помощник студентов МРМТ. Спрашивай как угодно:\n"
    "• «что у меня завтра?» — расписание\n"
    "• «когда звонки?», «что нового?», «как получить стипендию?»\n"
    "• или просто поболтаем\n\n"
    "Команды:\n"
    "/group ЭТЭ-31 — запомнить твою группу\n"
    "/schedule — расписание на сегодня и завтра\n"
    "/news — последние новости\n"
    "/subscribe — присылать новые новости сюда\n"
    "/unsubscribe — отключить рассылку\n"
    "/reset — забыть наш разговор"
)


def handle_message(m):
    chat = m["chat"]
    chat_id = chat["id"]
    text = (m.get("text") or "").strip()
    if not text:
        return
    private = chat["type"] == "private"
    mentioned = BOT_USERNAME and f"@{BOT_USERNAME}".lower() in text.lower()
    replied = (m.get("reply_to_message") or {}).get("from", {}).get("id") == BOT_ID
    if not (private or mentioned or replied or text.startswith("/")):
        return
    if BOT_USERNAME:
        text = re.sub(rf"@{BOT_USERNAME}", "", text, flags=re.I).strip()

    cmd, _, arg = text.partition(" ")
    cmd = cmd.lower().split("@")[0]
    arg = arg.strip()
    mid = m.get("message_id")

    if chat_id in PENDING_GROUP and not text.startswith("/"):
        PENDING_GROUP.discard(chat_id)
        GROUPS[chat_id] = text.upper()
        return send(chat_id, f"Запомнил: группа {GROUPS[chat_id]}.")

    if cmd in ("/start", "/help"):
        return send(chat_id, HELP)
    if cmd == "/reset":
        HISTORY.pop(chat_id, None)
        return send(chat_id, "Забыл всё, начнём заново.")
    if cmd == "/group":
        if not arg:
            PENDING_GROUP.add(chat_id)
            return send(chat_id, f"Сейчас группа: {GROUPS.get(chat_id) or DEFAULT_GROUP or 'не задана'}. "
                                 "Напиши название группы следующим сообщением, например: ЭТЭ-31")
        GROUPS[chat_id] = arg.upper()
        return send(chat_id, f"Запомнил: группа {GROUPS[chat_id]}.")
    if cmd == "/subscribe":
        SUBSCRIBERS.add(chat_id)
        return send(chat_id, "Готово, буду присылать новости с сайта сюда.")
    if cmd == "/unsubscribe":
        SUBSCRIBERS.discard(chat_id)
        return send(chat_id, "Рассылка отключена.")
    if cmd == "/news":
        try:
            items = mrmt.get_news(5)
            return send(chat_id, "\n\n".join(f"📰 {i['title']}\n{i['date']}\n{i['url']}" for i in items)
                        or "Новости не нашлись.")
        except Exception as e:  # noqa: BLE001
            return send(chat_id, f"Сайт не отвечает ({type(e).__name__}). Попробуй позже.")
    if cmd == "/schedule":
        group = arg or GROUPS.get(chat_id) or DEFAULT_GROUP
        if not group:
            return send(chat_id, "Сначала задай группу: /group ЭТЭ-31")
        text = f"Покажи расписание группы {group} на сегодня и завтра."

    tg("sendChatAction", chat_id=chat_id, action="typing")
    send(chat_id, ask_llm(chat_id, text), reply_to=None if private else mid)


def poll():
    offset = 0
    pool = ThreadPoolExecutor(max_workers=8)
    while True:
        try:
            res = tg("getUpdates", offset=offset, timeout=50, allowed_updates=["message"])
            for u in res.get("result", []):
                offset = u["update_id"] + 1
                if "message" in u:
                    pool.submit(_safe, handle_message, u["message"])
        except Exception as e:  # noqa: BLE001
            print("poll error:", e, flush=True)
            time.sleep(5)


def _safe(fn, *a):
    try:
        fn(*a)
    except Exception as e:  # noqa: BLE001
        print("handler error:", repr(e), flush=True)


# ---------------------------------------------------------------- рассылка новостей

def news_watcher():
    seen = None
    while True:
        try:
            items = mrmt.get_news(5)
            urls = {i["url"] for i in items}
            if seen is None:
                seen = urls  # первый запуск: не спамим старым
            else:
                for i in reversed(items):
                    if i["url"] not in seen:
                        msg = f"📰 {i['title']}\n{i['date']}\n\n{i['summary']}\n\n{i['url']}"
                        for cid in list(SUBSCRIBERS):
                            send(cid, msg)
                seen |= urls
        except Exception as e:  # noqa: BLE001
            print("news error:", e, flush=True)
        time.sleep(NEWS_CHECK_MINUTES * 60)


# ---------------------------------------------------------------- health-сервер для Render

class Health(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"Mrmt bot is running")

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, *a):
        pass


def main():
    global BOT_USERNAME, BOT_ID
    me = tg("getMe").get("result", {})
    BOT_USERNAME, BOT_ID = me.get("username", ""), me.get("id", 0)
    tg("deleteWebhook")
    print(f"Мрмт запущен как @{BOT_USERNAME}", flush=True)
    threading.Thread(target=news_watcher, daemon=True).start()
    threading.Thread(target=poll, daemon=True).start()
    HTTPServer(("0.0.0.0", PORT), Health).serve_forever()


if __name__ == "__main__":
    main()
