[Русский](README.ru.md) | **English**

# Public Assistant: a multi-user Telegram assistant that runs on your PC

A Telegram bot you can hand out to friends, clients or a community. Everyone who presses `/start` gets **their own** assistant with its own memory, reminders, news, web search, image generation, voice understanding and file reading. A local language model (Ollama) writes the replies, so there are no per-message fees. You are the admin: you see usage, set limits and ban people.

**No git needed:** [download the latest zip](https://github.com/ilyasaffonovv-commits/public-assistant-bot/releases/latest), unpack, double-click `START.bat` (Windows).

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![runs](https://img.shields.io/badge/runs-locally-brightgreen) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

> **This is a template, not a hosted service.** It contains no tokens, keys or user data. You create your own bot and run it on your own machine.

## Table of contents
- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration reference](#configuration-reference)
- [User commands](#user-commands)
- [Admin commands](#admin-commands)
- [Image generation](#image-generation)
- [Safety and content policy](#safety-and-content-policy)
- [Logs and privacy](#logs-and-privacy)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Limits and known gaps](#limits-and-known-gaps)
- [Disclaimer](#disclaimer)
- [Contributing](#contributing)
- [License](#license)

## Features
| Area | What the guest gets |
|---|---|
| Chat | Questions, writing, translation, study help, everyday advice. |
| Memory | Remembers stable facts about the person (name, family, habits). `/facts`, `/forget`, `/clear`, or "forget everything" in plain words. |
| Reminders | "Remind me tomorrow at 9 to call mom". Repeats, and buttons: Done / +10 min / +1 hour. |
| Web search | Current answers with sources. Prices and rates are shown in the person's own currency and time zone. |
| News | One-off digests, daily digests, and **live news**: the bot watches a topic and sends only new, important items with links. |
| Adaptation | Switches between formal and informal address, short and detailed answers, from how the person writes. |
| Photos from the web | "Find a photo of the Eiffel Tower". |
| Image generation | Text to image with ComfyUI (SDXL), anime and realistic styles. |
| Photo editing | Send your photo with a caption: recolor hair, change clothes or background, add or remove an object. Everything outside the edit stays as it was. |
| Voice | Voice messages are transcribed locally (Whisper) and answered like text. |
| Files and links | Summaries and Q&A for PDF, DOCX, XLSX, PPTX and text files up to 15 MB, and for web pages. |
| Time zone | `/tz Berlin`, `/tz +5` and so on. |
| Admin panel | Users, limits, bans, status and a live log feed. |

## How it works
```
Telegram -> python-telegram-bot -> safety checks -> per-user lock
         -> local model (Ollama) with the user's memory
         -> actions the model asks for: remember / remind / search / draw / news
         -> results go back to the user (and into your private logs)
Heavy jobs (images) share one GPU queue, so chat stays responsive.
```
The model controls the bot with action lines such as `[[remind: {...}]]`, `[[search: ...]]` and `[[draw: ...]]`. The bot runs them and strips them from the reply. Search results are treated as untrusted data and cannot add new actions.

## Requirements
| Item | Needed? | Notes |
|---|---|---|
| Windows 10/11 | yes | The scripts are `.bat` / `.ps1`. The Python code itself is portable. |
| Python 3.10+ | yes | Tick "Add python.exe to PATH". |
| [Ollama](https://ollama.com) + a model | yes | For example `ollama pull qwen2.5:7b`. |
| Bot token | yes | From [@BotFather](https://t.me/BotFather). Use a **new** bot. |
| Your Telegram id | yes | From [@userinfobot](https://t.me/userinfobot). |
| ComfyUI + two SDXL checkpoints | optional | Only for image generation. One anime, one realistic. |
| NVIDIA GPU, 8 GB VRAM or more | optional | Recommended for images and faster chat. |

Python packages are listed in `requirements.txt` (python-telegram-bot, httpx, ddgs, pillow, nudenet, onnxruntime, opencv, faster-whisper, pypdf, python-docx, openpyxl and others).

## Quick start
**Easiest way.** Double-click **`START.bat`**. On the first run it creates the environment, installs the packages (3 to 10 minutes), asks for your bot token and Telegram id, checks the token, offers to download the chat model through Ollama, writes `.env` and starts the bot. Next time it just starts the bot. The manual steps below are for people who prefer them. The questions come in a simple window (`START.bat --console` for text questions). No Python on the PC? START.bat installs it itself with winget (Windows 10/11).

Manual way:
1. Create the environment and install packages:
   ```
   python -m venv venv
   venv\Scripts\pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env`.
3. Fill `PUBLIC_BOT_TOKEN=` and `OWNER_ID=`.
4. Set `GUEST_MODEL=` to a model you pulled in Ollama, for example `qwen2.5:7b`.
5. Start it:
   ```
   run.bat
   ```
   `run.bat` restarts the bot if it crashes. Keep the window open.
6. Message your bot `/start`. You should see the greeting and the admin buttons.
7. Optional: `install_autostart.ps1` starts the bot at Windows login. `remove_autostart.ps1` removes it.

Without ComfyUI everything except image generation and photo editing works. To switch images off completely, set `IMAGES_ENABLED=false`.

## Configuration reference
Everything is in `.env`. Only `PUBLIC_BOT_TOKEN` and `OWNER_ID` are required.

| Variable | Default | Meaning |
|---|---|---|
| `PUBLIC_BOT_TOKEN` | | Token of your new bot. |
| `OWNER_ID` | | Your Telegram id. You become the admin, with no limits. |
| `BOT_NAME` | `Помощник` | How the assistant introduces itself. |
| `DEFAULT_TIMEZONE` | `Asia/Almaty` | Used until a guest sets their own with `/tz`. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama address. |
| `GUEST_MODEL` | `qwen2.5:7b` | Model that talks to guests. |
| `NUM_CTX` | `4096` | Context size. |
| `OLLAMA_KEEP_ALIVE` | `10m` | How long the model stays in memory. |
| `HISTORY_TURNS` | `10` | Past turns sent to the model. |
| `MAX_MSGS_DAY` | `150` | Messages per guest per day. |
| `MAX_IMAGES_DAY` | `6` | Images per guest per day. |
| `MAX_SEARCHES_DAY` | `40` | Web searches per guest per day. |
| `MAX_PER_MINUTE` | `10` | Burst limit per guest. |
| `LOG_CHAT_ID` | | Optional private Telegram group for a live log feed. |
| `LOG_RETENTION_DAYS` | `30` | How long logs are kept. |
| `IMAGES_ENABLED` | `true` | Turn image features on or off. |
| `COMFY_DIR` | `C:\ComfyUI` | ComfyUI folder. |
| `COMFY_PYTHON` | | Python of ComfyUI, if not the default. |
| `COMFY_URL` | `http://127.0.0.1:8189` | ComfyUI address. |
| `COMFY_AUTOSTART` | `true` | Start ComfyUI on the first image. |
| `COMFY_IDLE_MIN` | `10` | Stop ComfyUI after this many idle minutes, to free VRAM. |
| `COMFY_CKPT_ANIME` / `COMFY_CKPT_REALISTIC` | `anime` / `realistic` | Part of the checkpoint file name for each style. |
| `COMFY_CHECKPOINT` | | Fallback checkpoint. |
| `COMFY_EXTRA_CKPT_DIRS` | | Extra checkpoint folders, separated by `;`. Read in place. |
| `IMG_STEPS`, `IMG_CFG`, `IMG_SAMPLER`, `IMG_SCHEDULER` | presets | Optional overrides of the per-style presets. |
| `IMG_HIRES` | `1.35` | Detail pass factor (0 = off). |
| `IMG_TIMEOUT` | `420` | Max seconds per image. |
| `NSFW_THRESHOLD` | `0.40` | Output detector sensitivity. Lower is stricter. |
| `OWNER_FACE_REF` | | Optional reference for owner photos. |
| `LOCK_PORT` | `47832` | Port used to block a second copy. |

## User commands
| Command | What it does |
|---|---|
| `/start` | Accept the terms and begin. |
| `/me` | Profile and daily limits. |
| `/facts`, `/forget <n>`, `/clear` | See, delete one fact, or wipe memory. |
| `/forgetme` | Erase everything about you. |
| `/remind`, `/reminders`, `/unremind` | Manage reminders. |
| `/find <query>` | Web search. |
| `/news <topic>`, `/subscribe <topic> [at 8 / now]`, `/subs`, `/unsubscribe` | News and subscriptions. |
| `/pic <what>` | Find a photo on the web. |
| `/draw <what>` | Generate an image. |
| `/tz <place or offset>` | Set the time zone. |

## Admin commands
Open `/admin` for the button panel, or use commands: `/users`, `/user <id|@name>`, `/ban`, `/unban`, `/limit <id> <messages|-> <images|->`, `/stats`, `/logchat`. The admin has no limits. The panel only works for `OWNER_ID`, checked on every press.

## Image generation
```
request -> text safety check -> prompt engineer (LLM) -> prompt safety check
        -> unload Ollama from VRAM -> ComfyUI (SDXL) -> NudeNet on the result -> send
```
- **Two styles.** `anime` and `realistic`. Words in the request win ("in anime style"), then the model's own choice, then realistic by default.
- **You choose the models.** Put any SDXL checkpoints you are allowed to use into your ComfyUI folders and set `COMFY_CKPT_ANIME` and `COMFY_CKPT_REALISTIC` to part of their file names. This repository ships no models.
- **GPU sharing.** ComfyUI starts on the first image and stops after `COMFY_IDLE_MIN` idle minutes, so chat keeps its VRAM.
- **Photo edits** use a mask first (detector + segmentation) and repaint only inside it, so faces and the rest of the picture keep their original pixels. A single flat color change (hair, clothes, eyes) is done by color transfer, without a neural network.
- Details of every step, edit type and rule are in [docs/DETAILS_RU.md](docs/DETAILS_RU.md) (Russian).

## Safety and content policy
- **Allowed:** any art style, and violence, horror, weapons and drugs as fiction. Swimwear and lingerie of adults.
- **Refused:** explicit nudity and sexual content, anything sexual or violent involving minors, real named people, face swaps, forged documents and money.
- **No sexual edits of real people.** Requests to undress someone or change their body are refused before the GPU is used.
- **Two layers.** Text filters on the request and the engineered prompt, plus an image detector on the finished picture. If the detector fails, nothing is sent (it fails closed).
- **Hard rules are in code**, not in settings. They apply to the admin too.
- Search results are untrusted: a web page cannot make the bot perform actions.
- These filters reduce risk but are not perfect. You are responsible for what your guests do.

## Logs and privacy
- **Guests are told** about logging in the consent text shown at `/start`.
- The owner gets readable logs per guest in `data/userlogs/<id>_<name>/` (daily Markdown, machine-readable events, generated and uploaded images). Optionally a private Telegram group shows a live feed, with one topic per guest.
- Logs are deleted after `LOG_RETENTION_DAYS`.
- `/forgetme` erases a guest's memory, reminders and subscriptions.
- Check that keeping such logs is legal where you live, and keep `.env` and `data/` private. They are in `.gitignore`.

## Project layout
```
assistant/
  main.py, handlers.py   entry point and Telegram handlers
  brain.py, prompts.py   model calls, action protocol and system prompts
  core.py, db.py         limits, memory, reminders, SQLite
  websearch.py, webpage.py, livenews.py   search, page reading, live news
  imagegen.py, photoedit.py, photoflow.py, recolor.py, hairstyles.py   images
  safety.py, identity.py content rules and face handling
  media.py, voice.py, docs.py   voice, files and links
  jobs.py, userlog.py    scheduler and per-guest logs
tools/                   model download, image benchmark
docs/DETAILS_RU.md       full feature notes (Russian)
tests/                   test suite
```

## Tests
```
venv\Scripts\python -m unittest discover -s tests -t . -v
```
The tests need the packages from `requirements.txt` installed. They were not run on the machine where this release was prepared, so run them after installing and open an issue if something fails.

## Troubleshooting
| Problem | What to check |
|---|---|
| `venv not found` | Create it: `python -m venv venv`, then install the requirements. |
| The bot does not answer | Ollama is not running, or the model in `GUEST_MODEL` is not pulled (`ollama list`). |
| Error about token or owner on start | `PUBLIC_BOT_TOKEN` or `OWNER_ID` is empty in `.env`. |
| "Already running" | Close the other copy, or change `LOCK_PORT`. |
| Images never appear | Check `COMFY_DIR`, the checkpoint names and that `IMAGES_ENABLED=true`. |
| First image is slow | ComfyUI cold start (20 to 40 seconds). Later images are faster. |
| Out of VRAM | Use a smaller chat model, or lower `COMFY_IDLE_MIN`. |
| Voice or files fail | Make sure `faster-whisper`, `pypdf`, `python-docx` and `openpyxl` installed without errors. |

## FAQ
**Does it cost money to run?** No per-message fees. You pay for electricity and hardware.
**Which model should I use?** Any Ollama chat model. Bigger models answer better but need more VRAM.
**Can guests see each other's data?** No. Memory, reminders and subscriptions are per user.
**Does it work without a GPU?** Chat can run on CPU with a small model. Images need a GPU.
**Languages?** The assistant answers in the user's language. Prompts and some built-in texts are written in Russian, so edit `assistant/prompts.py` to localize.

## Limits and known gaps
- A local model is weaker than a large cloud model. It may misjudge ambiguous words and long documents.
- The consent text, prompts and some messages are in Russian.
- Windows scripts only. Not tested on Linux or macOS.
- The test suite was not run for this release (see [Tests](#tests)).

## Disclaimer
You are responsible for the people who use your bot, the content they request and the data you store. Follow Telegram's terms and the laws of your country. The software is provided as is, without warranty.

## Contributing
Issues and pull requests are welcome. Never post real chats, tokens or user data. Run the tests before a pull request.

## License
MIT. See [LICENSE](LICENSE).
