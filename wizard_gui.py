"""Tiny window helpers for the setup wizards. Standard library only (tkinter).

pick_language() -> "ru" | "en" | None       two big buttons
run_form(title, intro, fields, ok_text, cancel_text) -> dict | None
    field = {"key", "label", "hint", "kind": "text"|"secret"|"choice"|"check",
             "default", "choices": [(value, label)], "validate": f(value)->str|None}
    validate returns None when fine, or a plain-language error shown under the field.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def available() -> bool:
    try:
        r = tk.Tk()
        r.destroy()
        return True
    except Exception:
        return False


def pick_language() -> str | None:
    root = tk.Tk()
    root.title("Language / Язык")
    root.geometry("320x140")
    root.resizable(False, False)
    out: list[str | None] = [None]

    def pick(v: str) -> None:
        out[0] = v
        root.destroy()

    ttk.Label(root, text="Language / Язык", font=("Segoe UI", 12)).pack(pady=14)
    f = ttk.Frame(root)
    f.pack()
    ttk.Button(f, text="English", width=12, command=lambda: pick("en")).pack(side="left", padx=8)
    ttk.Button(f, text="Русский", width=12, command=lambda: pick("ru")).pack(side="left", padx=8)
    root.mainloop()
    return out[0]


def run_form(title: str, intro: str, fields: list[dict], ok_text: str, cancel_text: str) -> dict | None:
    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    body = ttk.Frame(root, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=title, font=("Segoe UI", 13, "bold")).pack(anchor="w")
    if intro:
        ttk.Label(body, text=intro, wraplength=460, justify="left").pack(anchor="w", pady=(4, 10))

    vars_: dict[str, tk.Variable] = {}
    errs: dict[str, ttk.Label] = {}
    for f in fields:
        box = ttk.Frame(body)
        box.pack(fill="x", pady=4)
        kind = f.get("kind", "text")
        if kind == "check":
            v: tk.Variable = tk.BooleanVar(value=bool(f.get("default", False)))
            ttk.Checkbutton(box, text=f["label"], variable=v).pack(anchor="w")
        else:
            ttk.Label(box, text=f["label"]).pack(anchor="w")
            if kind == "choice":
                v = tk.StringVar(value=f.get("default", f["choices"][0][0]))
                for val, lab in f["choices"]:
                    ttk.Radiobutton(box, text=lab, value=val, variable=v).pack(anchor="w")
            else:
                v = tk.StringVar(value=f.get("default", ""))
                ttk.Entry(box, textvariable=v, width=58, show="*" if kind == "secret" else "").pack(anchor="w")
        if f.get("hint"):
            ttk.Label(box, text=f["hint"], foreground="#666", wraplength=460, justify="left").pack(anchor="w")
        e = ttk.Label(box, text="", foreground="#b00020", wraplength=460, justify="left")
        e.pack(anchor="w")
        vars_[f["key"]] = v
        errs[f["key"]] = e

    result: list[dict | None] = [None]

    def submit() -> None:
        good = True
        for f in fields:
            val = vars_[f["key"]].get()
            if isinstance(val, str):
                val = val.strip()
            msg = f["validate"](val) if f.get("validate") else None
            errs[f["key"]].config(text=msg or "")
            if msg:
                good = False
        if good:
            result[0] = {f["key"]: (vars_[f["key"]].get().strip() if isinstance(vars_[f["key"]].get(), str)
                                    else vars_[f["key"]].get()) for f in fields}
            root.destroy()

    row = ttk.Frame(body)
    row.pack(fill="x", pady=(10, 0))
    ttk.Button(row, text=ok_text, command=submit).pack(side="right")
    ttk.Button(row, text=cancel_text, command=root.destroy).pack(side="right", padx=8)
    root.bind("<Return>", lambda e: submit())
    root.mainloop()
    return result[0]


def info(title: str, text: str, button: str = "OK") -> None:
    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    ttk.Label(root, text=text, wraplength=440, justify="left", padding=16).pack()
    ttk.Button(root, text=button, command=root.destroy).pack(pady=(0, 14))
    root.mainloop()


def ask_yes(title: str, text: str, yes_text: str = "Yes", no_text: str = "No") -> bool:
    root = tk.Tk()
    root.title(title)
    root.resizable(False, False)
    out = [False]

    def pick(v: bool) -> None:
        out[0] = v
        root.destroy()

    ttk.Label(root, text=text, wraplength=440, justify="left", padding=16).pack()
    row = ttk.Frame(root)
    row.pack(pady=(0, 14))
    ttk.Button(row, text=yes_text, command=lambda: pick(True)).pack(side="left", padx=6)
    ttk.Button(row, text=no_text, command=lambda: pick(False)).pack(side="left", padx=6)
    root.mainloop()
    return out[0]
