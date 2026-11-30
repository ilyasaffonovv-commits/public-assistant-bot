[Русский](README.ru.md) | **English**

# Public Assistant: your own Telegram helper for friends and clients

## What it is
A Telegram bot you can hand out to other people. Each person sends `/start` and gets **their own** helper. It remembers them, sets reminders, searches the web, sends news, draws pictures, understands voice messages and reads files.

It all runs on your computer. You are the admin: you see users, can ban them and set limits.

This is a template, not a service. The bot answers with a local model (Ollama), so replies cost nothing.

## What you need
- Windows and Python 3.10 or newer (python.org, tick **Add python.exe to PATH**).
- Ollama (ollama.com) and any model, for example `ollama pull qwen2.5:7b`.
- A new bot from @BotFather: the token.
- Your numeric Telegram id (message @userinfobot).
- For pictures (optional): ComfyUI and two SDXL models (one for anime, one for realistic). Without them the bot works, it just can't draw.
- Voice and files need nothing extra. Everything is in `requirements.txt`.

## How to run it
1. Open the project folder in a terminal and make an environment:
   ```
   python -m venv venv
   venv\Scripts\pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env`.
3. Open `.env` and fill two lines: `PUBLIC_BOT_TOKEN=` (the token) and `OWNER_ID=` (your id).
4. Set `GUEST_MODEL=` to the model you pulled in Ollama, for example `qwen2.5:7b`.
5. Double-click `run.bat`. Keep the window open.
6. Message your bot `/start`. You should get a greeting and the admin buttons.

Pictures stay off if you have no ComfyUI. To switch them off for good, set `IMAGES_ENABLED=false`.

## Change it for yourself
Everything is in `.env`:
- `BOT_NAME`: what the bot calls itself.
- `DEFAULT_TIMEZONE`: default time zone (for example `Europe/Berlin`).
- `MAX_MSGS_DAY`, `MAX_IMAGES_DAY`, `MAX_SEARCHES_DAY`: daily limits per person.
- `LOG_RETENTION_DAYS`: how many days to keep logs.
- `COMFY_DIR`, `COMFY_CKPT_ANIME`, `COMFY_CKPT_REALISTIC`: path to ComfyUI and part of your model file names.

Start with Windows: `install_autostart.ps1`. Remove it: `remove_autostart.ps1`.

## Admin commands
`/admin` opens the panel. Or use commands: `/users`, `/ban`, `/unban`, `/limit`, `/stats`, `/logchat`.

All other features (reminders, news, photo edits, files) are described in [docs/DETAILS_RU.md](docs/DETAILS_RU.md) (Russian).

## If it doesn't work
- **`venv not found`.** You skipped step 1. Make the environment.
- **The bot doesn't answer.** Check that Ollama is running and the model in `GUEST_MODEL` is downloaded (`ollama list`).
- **The window closes with a token error.** `PUBLIC_BOT_TOKEN` or `OWNER_ID` is empty in `.env`.
- **"Already running".** Close the other copy of the bot. If that doesn't help, change `LOCK_PORT`.
- **Pictures don't render.** Check `COMFY_DIR` and that the model files are where the bot looks.

## Good to know
- The bot writes guests' chat logs on your PC. Guests are told about it in the consent text at `/start`. Check that this is legal where you live.
- There are filters against banned content (children, explicit material), but they are not perfect. You are responsible for what your guests do.
- Never publish `.env` or the `data` folder.
