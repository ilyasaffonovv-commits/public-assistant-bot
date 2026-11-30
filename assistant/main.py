"""Entry point: python -m assistant.main"""

from __future__ import annotations

import logging
import socket
import sys
from logging.handlers import RotatingFileHandler

from telegram import BotCommand, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from assistant import config as config_mod
from assistant import handlers as h
from assistant import jobs
from assistant.brain import Brain
from assistant.core import Assistant, Svc
from assistant.db import Database
from assistant.imagegen import Comfy
from assistant.safety import NudeGuard
from assistant.userlog import Feed, UserLog

log = logging.getLogger("assistant")

def setup_logging(cfg) -> None:
    (cfg.root / "logs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = RotatingFileHandler(cfg.root / "logs" / "assistant.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[fh, sh])
    for noisy in ("httpx", "httpcore", "telegram.ext", "apscheduler"):
        logging.getLogger(noisy).setLevel(logging.WARNING)  # httpx would print the bot token in URLs at INFO


def single_instance(port: int) -> socket.socket | None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        s.listen(1)
        return s
    except OSError:
        return None


def build(cfg) -> Application:
    db = Database(cfg.db_path)
    brain, comfy = Brain(cfg), Comfy(cfg)
    guard = NudeGuard(cfg.nsfw_threshold)
    ulog, feed = UserLog(cfg.logs_dir, cfg.tz), Feed(db, cfg.log_chat_id)
    svc = Svc(cfg, db, brain, comfy, guard, ulog, feed, assistant=None)  # type: ignore[arg-type]
    svc.assistant = Assistant(cfg, db, brain, comfy, guard, ulog, feed)

    async def post_init(app: Application) -> None:
        await app.bot.set_my_commands([BotCommand(c, d) for c, d in h.USER_COMMANDS])
        if cfg.owner_id:  # if the owner has not opened the chat yet this fails and is retried from their first message
            app.bot_data["owner_menu"] = await h.set_owner_menu(app.bot, cfg.owner_id)
            await h.notify_owner_started(app, svc)
        me = await app.bot.get_me()
        log.info("started as @%s, owner=%s, brain=%s, log feed=%s", me.username, cfg.owner_id, cfg.model, feed.chat_id)

    async def post_shutdown(app: Application) -> None:
        comfy.stop()

    app = (
        Application.builder().token(cfg.token).concurrent_updates(True)
        .post_init(post_init).post_shutdown(post_shutdown).build()
    )
    app.bot_data["svc"] = svc

    private = filters.ChatType.PRIVATE
    simple = {
        "start": h.cmd_start, "help": h.cmd_help, "facts": h.cmd_facts, "forget": h.cmd_forget, "clear": h.cmd_clear,
        "forgetme": h.cmd_forgetme, "tz": h.cmd_tz, "me": h.cmd_me, "remind": h.cmd_remind,
        "reminders": h.cmd_reminders, "unremind": h.cmd_unremind, "subscribe": h.cmd_subscribe,
        "unsubscribe": h.cmd_unsubscribe, "subs": h.cmd_subs, "users": h.cmd_users, "user": h.cmd_user,
        "ban": h.cmd_ban, "unban": h.cmd_unban, "limit": h.cmd_limit, "stats": h.cmd_stats, "admin": h.cmd_admin,
    }
    for name, fn in simple.items():
        app.add_handler(CommandHandler(name, fn, filters=private))
    for name in ("draw", "pic", "find", "news"):
        app.add_handler(CommandHandler(name, h._command(name), filters=private))
    app.add_handler(CommandHandler("logchat", h.cmd_logchat))  # also works inside the owner's log group

    app.add_handler(CallbackQueryHandler(h.on_consent, pattern=r"^consent:"))
    app.add_handler(CallbackQueryHandler(h.on_forget, pattern=r"^forget:"))
    app.add_handler(CallbackQueryHandler(h.on_reminder_button, pattern=r"^rem:"))
    app.add_handler(CallbackQueryHandler(h.on_orig, pattern=r"^orig:"))
    app.add_handler(CallbackQueryHandler(h.on_hd, pattern=r"^hd:"))
    app.add_handler(CallbackQueryHandler(h.on_admin, pattern=r"^adm:"))
    app.add_handler(MessageHandler(private & (filters.PHOTO | filters.Document.IMAGE), h.on_photo))
    app.add_handler(MessageHandler(private & filters.Document.ALL & ~filters.Document.IMAGE, h.on_document))
    app.add_handler(MessageHandler(private & (filters.VOICE | filters.AUDIO | filters.VIDEO_NOTE), h.on_voice))
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, h.on_text))
    app.add_error_handler(h.on_error)

    jq = app.job_queue
    jq.run_repeating(jobs.tick_reminders, interval=20, first=10)
    jq.run_repeating(jobs.tick_news, interval=300, first=60)
    jq.run_repeating(jobs.tick_live, interval=300, first=90)
    jq.run_repeating(jobs.housekeeping, interval=3600, first=120)
    return app


def main() -> int:
    cfg = config_mod.load()
    setup_logging(cfg)
    if not cfg.token:
        print("PUBLIC_BOT_TOKEN не задан. Создай бота у @BotFather и впиши токен в .env (см. .env.example).")
        return 2
    if not cfg.owner_id:
        print("OWNER_ID не задан в .env — без него некому быть админом.")
        return 2
    lock = single_instance(cfg.lock_port)
    if lock is None:
        print(f"Уже запущено (порт {cfg.lock_port} занят).")
        return 3
    app = build(cfg)
    app.run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY], drop_pending_updates=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
