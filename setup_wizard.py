"""First-run setup wizard for Public Assistant. Standard library only.

Run it through START.bat (double click). It:
  1. creates the virtual environment and installs the packages,
  2. asks for the bot token and your Telegram id (and checks the token),
  3. checks Ollama and offers to download the chat model,
  4. writes .env,
  5. starts the bot.

Flags (for tests and advanced use): --no-install  --no-launch  --reset  --console  --lang ru|en
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"
VENV_PY = ROOT / "venv" / "Scripts" / "python.exe"
if os.name != "nt":
    VENV_PY = ROOT / "venv" / "bin" / "python"

T = {
    "ru": {
        "title": "Public Assistant: первая настройка",
        "py_old": "Нужен Python 3.10 или новее. Сейчас: {v}. Поставь с python.org (галочка Add python.exe to PATH).",
        "venv": "Создаю окружение (один раз)...",
        "pip": "Ставлю пакеты. Это 3-10 минут, окно не закрывай...",
        "pip_fail": "Пакеты не поставились. Проверь интернет и запусти START.bat ещё раз. Подробности выше.",
        "have_env": "Настройки уже есть (.env). Пропускаю вопросы. Чтобы задать заново: START.bat --reset",
        "token_q": "Токен бота (создай нового у @BotFather: /newbot). Вставь и нажми Enter",
        "token_bad": "Токен не подходит: Telegram его не принял. Проверь, что скопировал целиком.",
        "token_ok": "Бот найден: @{u}",
        "token_offline": "Не смог проверить токен (нет связи с Telegram). Продолжаю, проверь потом.",
        "token_fmt": "Токен выглядит странно. Он такой: 123456789:AA... Попробуй ещё раз.",
        "owner_q": "Твой Telegram id (число). Узнать: напиши боту @userinfobot. Вставь и нажми Enter",
        "owner_bad": "Нужно только число, например 123456789.",
        "name_q": "Как бот называет себя? (Enter = «Помощник»)",
        "ollama_ok": "Ollama работает.",
        "ollama_down": "Ollama не запущена или не установлена. Скачай с ollama.com и запусти. Бот стартует, но отвечать не будет, пока её нет.",
        "model_missing": "Модель {m} ещё не скачана.",
        "model_pull": "Скачать её сейчас? (~5 ГБ) [Y/n]",
        "model_pulling": "Скачиваю {m}...",
        "model_nopull": "Команда ollama не найдена. Скачай модель сам: ollama pull {m}",
        "model_ok": "Модель {m} есть.",
        "img_q": "Есть ли у тебя ComfyUI для картинок? Если нет, картинки выключатся. [y/N]",
        "img_path": "Путь к папке ComfyUI (Enter = C:\\ComfyUI)",
        "saved": "Готово: настройки сохранены в .env",
        "launch": "Запускаю бота. Окно не закрывай. Напиши своему боту /start.",
        "skip_launch": "Запуск пропущен (--no-launch).",
        "aborted": "Остановлено.",
        "f_intro": "Ответь на несколько вопросов. Потом программа сама поставит всё нужное (это 3-10 минут) и запустит бота.",
        "f_token": "Токен бота", "f_token_h": "Создай бота у @BotFather командой /newbot и вставь токен сюда.",
        "f_owner": "Твой Telegram id (число)", "f_owner_h": "Напиши боту @userinfobot, он ответит твоим id.",
        "f_name": "Как бот называет себя? (можно пусто)", "f_img": "У меня есть ComfyUI для картинок",
        "f_path": "Папка ComfyUI", "ok": "Дальше", "cancel": "Отмена",
        "installing": "Идёт установка пакетов. Это окно с чёрным фоном не закрывай, оно закроется само.",
    },
    "en": {
        "title": "Public Assistant: first-time setup",
        "py_old": "Python 3.10 or newer is required. You have: {v}. Get it from python.org (tick Add python.exe to PATH).",
        "venv": "Creating the environment (once)...",
        "pip": "Installing packages. This takes 3-10 minutes, keep the window open...",
        "pip_fail": "Package install failed. Check your internet and run START.bat again. Details are above.",
        "have_env": "Settings already exist (.env). Skipping questions. To redo them: START.bat --reset",
        "token_q": "Bot token (create a new bot with @BotFather: /newbot). Paste it and press Enter",
        "token_bad": "Telegram did not accept this token. Check that you copied all of it.",
        "token_ok": "Bot found: @{u}",
        "token_offline": "Could not check the token (no connection to Telegram). Continuing, check it later.",
        "token_fmt": "That token looks wrong. It looks like 123456789:AA... Try again.",
        "owner_q": "Your Telegram id (a number). Find it by messaging @userinfobot. Paste it and press Enter",
        "owner_bad": "Digits only, for example 123456789.",
        "name_q": "What should the bot call itself? (Enter = Помощник)",
        "ollama_ok": "Ollama is running.",
        "ollama_down": "Ollama is not running or not installed. Get it at ollama.com and start it. The bot will start but will not answer until Ollama is up.",
        "model_missing": "Model {m} is not downloaded yet.",
        "model_pull": "Download it now? (~5 GB) [Y/n]",
        "model_pulling": "Downloading {m}...",
        "model_nopull": "The ollama command was not found. Download the model yourself: ollama pull {m}",
        "model_ok": "Model {m} is available.",
        "img_q": "Do you have ComfyUI for images? If not, images will be switched off. [y/N]",
        "img_path": "Path to the ComfyUI folder (Enter = C:\\ComfyUI)",
        "saved": "Done: settings saved to .env",
        "launch": "Starting the bot. Keep this window open. Message your bot /start.",
        "skip_launch": "Launch skipped (--no-launch).",
        "aborted": "Stopped.",
        "f_intro": "Answer a few questions. The program then installs everything (3-10 minutes) and starts the bot.",
        "f_token": "Bot token", "f_token_h": "Create a bot with @BotFather (/newbot) and paste the token here.",
        "f_owner": "Your Telegram id (a number)", "f_owner_h": "Message @userinfobot, it replies with your id.",
        "f_name": "What should the bot call itself? (may be empty)", "f_img": "I have ComfyUI for images",
        "f_path": "ComfyUI folder", "ok": "Next", "cancel": "Cancel",
        "installing": "Installing packages. Keep the black window open, it closes by itself.",
    },
}
L = T["en"]


def say(key: str, **kw) -> None:
    print(L[key].format(**kw))


def ask(key: str, default: str = "") -> str:
    try:
        return input(L[key] + ": ").strip() or default
    except EOFError:
        print()
        sys.exit(1)


def yes(key: str, default_yes: bool, **kw) -> bool:
    try:
        a = input(L[key].format(**kw) + " ").strip().lower()
    except EOFError:
        sys.exit(1)
    if not a:
        return default_yes
    return a[0] in "yд1"


def pick_language(argv: list[str]) -> str:
    if "--lang" in argv:
        i = argv.index("--lang")
        if i + 1 < len(argv) and argv[i + 1] in T:
            return argv[i + 1]
    try:
        a = input("Language / Язык:  1 = English,  2 = Русский  [1/2]: ").strip()
    except EOFError:
        sys.exit(1)
    return "ru" if a == "2" else "en"


def read_env_value(key: str) -> str:
    if not ENV.exists():
        return ""
    for line in ENV.read_text(encoding="utf-8").splitlines():
        m = re.match(rf"\s*{re.escape(key)}\s*=\s*(.*)$", line)
        if m:
            return m.group(1).strip()
    return ""


def write_env(values: dict[str, str]) -> None:
    base = ENV_EXAMPLE.read_text(encoding="utf-8") if ENV_EXAMPLE.exists() else ""
    lines = base.splitlines()
    done = set()
    for i, line in enumerate(lines):
        m = re.match(r"\s*#?\s*([A-Z][A-Z0-9_]*)\s*=", line)
        if m and m.group(1) in values and m.group(1) not in done and not line.lstrip().startswith("#"):
            lines[i] = f"{m.group(1)}={values[m.group(1)]}"
            done.add(m.group(1))
    for k, v in values.items():
        if k not in done:
            lines.append(f"{k}={v}")
    ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_token(token: str) -> tuple[str, str]:
    """-> ('ok', username) | ('bad', '') | ('offline', '')"""
    if os.environ.get("WIZARD_NO_NET"):
        return ("offline", "")
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/getMe", timeout=10) as r:
            data = json.load(r)
        return ("ok", data["result"].get("username", "")) if data.get("ok") else ("bad", "")
    except urllib.error.HTTPError as e:
        return ("bad", "") if e.code in (401, 404) else ("offline", "")
    except Exception:
        return ("offline", "")


def ollama_models(url: str) -> list[str] | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=4) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return None


def ensure_venv(no_install: bool) -> None:
    if no_install:
        return
    if not VENV_PY.exists():
        say("venv")
        subprocess.check_call([sys.executable, "-m", "venv", str(ROOT / "venv")])
    marker = ROOT / "venv" / ".deps_ok"
    req = ROOT / "requirements.txt"
    stamp = str(req.stat().st_mtime_ns) if req.exists() else ""
    if marker.exists() and marker.read_text() == stamp:
        return
    say("pip")
    rc = subprocess.call([str(VENV_PY), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req)])
    if rc != 0:
        say("pip_fail")
        sys.exit(1)
    marker.write_text(stamp)


def gui_questions(lang: str) -> bool:
    """Ask the questions in a window and write .env. Returns False if the user cancelled."""
    import wizard_gui as g
    global L
    L = T[lang]
    state = {"user": ""}

    def v_token(v: str) -> str | None:
        if not re.fullmatch(r"\d{6,}:[A-Za-z0-9_-]{20,}", v):
            return L["token_fmt"]
        status, user = check_token(v)
        if status == "bad":
            return L["token_bad"]
        state["user"] = user
        return None

    def v_owner(v: str) -> str | None:
        return None if v.isdigit() else L["owner_bad"]

    fields = [
        {"key": "token", "label": L["f_token"], "hint": L["f_token_h"], "validate": v_token},
        {"key": "owner", "label": L["f_owner"], "hint": L["f_owner_h"], "validate": v_owner},
        {"key": "name", "label": L["f_name"]},
        {"key": "img", "label": L["f_img"], "kind": "check", "default": False},
        {"key": "path", "label": L["f_path"], "default": "C:\\ComfyUI"},
    ]
    res = g.run_form(L["title"], L["f_intro"], fields, L["ok"], L["cancel"])
    if res is None:
        return False
    values = {"PUBLIC_BOT_TOKEN": res["token"], "OWNER_ID": res["owner"],
              "IMAGES_ENABLED": "true" if res["img"] else "false"}
    if res["name"]:
        values["BOT_NAME"] = res["name"]
    if res["img"]:
        values["COMFY_DIR"] = res["path"]
    write_env(values)
    return True


def main(argv: list[str]) -> int:
    global L
    os.chdir(ROOT)
    use_gui = False
    lang = None
    if "--console" not in argv:
        try:
            import wizard_gui as g
            if g.available():
                use_gui = True
                if "--lang" in argv and argv.index("--lang") + 1 < len(argv) and argv[argv.index("--lang") + 1] in T:
                    lang = argv[argv.index("--lang") + 1]
                else:
                    lang = g.pick_language()
                    if lang is None:
                        return 1
        except Exception:
            use_gui = False
    L = T[lang] if use_gui else T[pick_language(argv)]
    print("\n=== " + L["title"] + " ===\n")
    if sys.version_info < (3, 10):
        say("py_old", v=sys.version.split()[0])
        return 1
    need_q = not (ENV.exists() and read_env_value("PUBLIC_BOT_TOKEN") and read_env_value("OWNER_ID")) or "--reset" in argv
    if use_gui and need_q:
        if not gui_questions(lang):
            return 1
        print(L["installing"])
    ensure_venv("--no-install" in argv)

    reuse = ENV.exists() and read_env_value("PUBLIC_BOT_TOKEN") and read_env_value("OWNER_ID") and "--reset" not in argv
    if reuse:
        say("have_env")
    else:
        values: dict[str, str] = {}
        while True:
            token = ask("token_q")
            if not re.fullmatch(r"\d{6,}:[A-Za-z0-9_-]{20,}", token):
                say("token_fmt")
                continue
            status, user = check_token(token)
            if status == "bad":
                say("token_bad")
                continue
            say("token_ok", u=user) if status == "ok" else say("token_offline")
            values["PUBLIC_BOT_TOKEN"] = token
            break
        while True:
            owner = ask("owner_q")
            if owner.isdigit():
                values["OWNER_ID"] = owner
                break
            say("owner_bad")
        name = ask("name_q")
        if name:
            values["BOT_NAME"] = name
        if yes("img_q", False):
            values["IMAGES_ENABLED"] = "true"
            path = ask("img_path", "C:\\ComfyUI")
            values["COMFY_DIR"] = path
        else:
            values["IMAGES_ENABLED"] = "false"
        write_env(values)
        say("saved")

    url = read_env_value("OLLAMA_URL") or "http://127.0.0.1:11434"
    model = read_env_value("GUEST_MODEL") or "qwen2.5:7b"
    have = ollama_models(url)
    if have is None:
        say("ollama_down")
    else:
        say("ollama_ok")
        if not any(m == model or m.split(":")[0] == model.split(":")[0] and ":" not in model for m in have):
            say("model_missing", m=model)
            if shutil.which("ollama") and yes("model_pull", True):
                say("model_pulling", m=model)
                subprocess.call(["ollama", "pull", model])
            elif not shutil.which("ollama"):
                say("model_nopull", m=model)
        else:
            say("model_ok", m=model)

    if "--no-launch" in argv:
        say("skip_launch")
        return 0
    say("launch")
    return subprocess.call([str(ROOT / "run.bat")] if os.name == "nt" else [str(VENV_PY), "-m", "assistant.main"])


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print("\n" + L["aborted"])
        sys.exit(1)
