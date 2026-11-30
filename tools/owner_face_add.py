"""Add one more reference face of the owner (another angle, glasses, light): python tools/owner_face_add.py photo.jpg
The photo stays where it is; only a 128-number vector is written next to owner_sface.npy (owner_sface_2.npy, _3, ...).
Check a photo without saving anything: add --check."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import config, identity  # noqa: E402


def main(argv: list[str]) -> int:
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    if len(files) != 1 or not Path(files[0]).is_file():
        print(__doc__)
        return 2
    cfg = config.load()
    ref = cfg.owner_face_ref
    if ref is None or not ref.is_file():
        print("Основного эталона нет:", ref)
        return 1
    m = identity.FaceMatcher(cfg.models_dir / "faces")
    png = Path(files[0]).read_bytes()
    sim = m.owner_similarity(png, ref)
    if sim is None:
        print("Лицо на фото не найдено.")
        return 1
    print(f"Сходство с текущими эталонами: {sim:.3f} (порог отказа гостю 0.50)")
    if check:
        return 0
    n = 2
    while ref.with_name(f"{ref.stem}_{n}.npy").exists():
        n += 1
    dest = ref.with_name(f"{ref.stem}_{n}.npy")
    if not m.add_owner_reference(png, dest):
        print("Не получилось.")
        return 1
    print("Добавлено:", dest.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
