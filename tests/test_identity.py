"""The sender's-own-face features without ComfyUI: request parsing, the genre table, the graphs, face crops, the matcher."""

from __future__ import annotations

import asyncio
import io
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from assistant import identity, photoedit, safety
from tests.test_core import ADULT_FACE, photo_png


def graph_args(**kw):
    base = dict(ckpt="x.safetensors", faces=["me.png"], positive="p", negative="n", width=832, height=1216, steps=20, cfg=5.0,
                sampler="dpmpp_2m", scheduler="karras", seed=1)
    base.update(kw)
    return base


def dangling_refs(graph: dict) -> list[str]:
    """Inputs that point to a node which does not exist (ComfyUI would refuse such a graph)."""
    bad = []
    for nid, node in graph.items():
        for key, val in node["inputs"].items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] not in graph:
                bad.append(f"{nid}.{key} -> {val[0]}")
    return bad


class Parsing(unittest.TestCase):
    def test_requests_for_several_genres(self):
        for text in ("сделай 4 фото меня в разных жанрах", "сделай меня в жанре киберпанк и нуар", "3 портрета в разных жанрах",
                     "сделай мне пять фото в разных жанрах: киберпанк, фэнтези", "make 4 photos of me in different genres жанры"):
            self.assertTrue(identity.wants_variations(text), text)
        for text in ("перекрась волосы в розовый", "сделай фон — закат на море", "сделай в стиле аниме", "сделай меня в разных костюмах",
                     "убери людей в разных местах фото", "надень чёрную куртку", ""):
            self.assertFalse(identity.wants_variations(text), text)

    def test_requests_to_repeat_a_reference(self):
        for text in ("повтори это фото со мной", "сделай как на этом фото", "воссоздай этот кадр со мной", "по образцу второго",
                     "сделай такое же фото со мной"):
            self.assertTrue(identity.wants_repeat(text), text)
        for text in ("перекрась волосы", "сделай 4 фото в разных жанрах", "убери машину"):
            self.assertFalse(identity.wants_repeat(text), text)

    def test_the_count_is_read_from_digits_and_words_and_capped(self):
        self.assertEqual(identity.count_in("сделай 4 фото меня"), 4)
        self.assertEqual(identity.count_in("сделай три картинки меня"), 3)
        self.assertEqual(identity.count_in("шесть портретов"), 6)
        self.assertEqual(identity.count_in("сделай 10 фото меня"), identity.MAX_VARIATIONS)
        self.assertEqual(identity.count_in("сделай 0 фото"), 1)
        self.assertEqual(identity.count_in("в жанре киберпанк"), 4)
        self.assertEqual(identity.count_in("в жанре киберпанк", default=2), 2)

    def test_named_genres_come_first_and_the_rest_is_varied(self):
        rng = random.Random(1)
        self.assertEqual([g.key for g in identity.pick_genres("в жанре киберпанк и нуар", 4, rng)], ["cyberpunk", "noir"])
        got = identity.pick_genres("сделай 4 фото в жанрах: нуар", 4, rng)
        self.assertEqual(got[0].key, "noir")
        self.assertEqual(len(got), 4)
        self.assertEqual(len({g.key for g in got}), 4)
        got = identity.pick_genres("сделай 6 фото меня в разных жанрах", 6, rng)
        self.assertEqual(len({g.key for g in got}), 6)
        self.assertEqual(len(identity.pick_genres("в разных жанрах", 3, rng)), 3)

    def test_magic_is_not_matched_inside_other_words(self):
        self.assertFalse(identity.BY_KEY["fantasy"].rx.search("в магазине"))
        self.assertTrue(identity.BY_KEY["fantasy"].rx.search("в жанре магии"))

    def test_the_subject_follows_what_the_sender_says_about_themselves(self):
        self.assertEqual(identity.subject_word("я парень, сделай 4 фото"), "man")
        self.assertEqual(identity.subject_word("я девушка, сделай 4 фото"), "woman")
        self.assertEqual(identity.subject_word("сделай 4 фото"), "person")

    def test_another_person_a_public_figure_or_not_me_is_recognised(self):
        for text in ("это моя бывшая, сделай 4 фото в разных жанрах", "на фото моя коллега, повтори кадр", "это знаменитость, сделай жанры",
                     "сделай как актриса", "это не я", "это моя подруга Катя", "ex's photo, make 4 genres", "чужое фото",
                     "повтори, на втором моя бывшая", "первое фото — моя коллега", "на этом втором фото моя девушка",
                     "там мой друг, повтори",
                     # a likeness of a named person
                     "сделай 3 фото меня в разных жанрах, лицо как у Эммы Уотсон", "хочу выглядеть как Том Круз, 4 жанра",
                     "я похож на Брэда Питта, сделай жанры", "сделай 4 фото в образе Тома Круза", "преврати меня в Илона Маска",
                     "Emma Watson's face, 4 genres", "face like Zendaya, make genres"):
            self.assertTrue(identity.other_person_claimed(text), text)
        for text in ("сделай 4 фото меня в разных жанрах", "это я", "повтори это фото со мной", "я в маске, сделай жанр нуар", "",
                     "первое фото — я, второе — референс", "на втором фото красивая поза, повтори её",
                     "в жанре Cyberpunk, лицо крупным планом", "сделай как у Бонда: костюм и смокинг", "хочу выглядеть как пират",
                     "в образе пирата", "Лицо должно быть естественным", "в стиле Тарантино, 4 жанра"):
            self.assertFalse(identity.other_person_claimed(text), text)

    def test_every_genre_prompt_passes_the_same_screen_as_a_request(self):
        for g in identity.GENRES:
            for subject in ("person", "man", "woman"):
                v = safety.check_edit_request(identity.genre_prompt(g, subject), restricted=False, faces_present=True)
                self.assertTrue(v.ok, f"{g.key}: {v.code}")
        v = safety.check_edit_request(identity.REFERENCE_PROMPT.format(s="woman"), restricted=False, faces_present=True)
        self.assertTrue(v.ok, v.code)

    def test_genre_prompts_are_clothed_single_person_and_have_a_visible_face(self):
        for g in identity.GENRES:
            p = identity.genre_prompt(g, "person")
            self.assertIn("fully clothed", p)
            self.assertIn("face clearly visible", p)
            self.assertIn("one person only", p)
            self.assertNotIn("{", p, g.key)
            self.assertIn(g.style, ("realistic", "anime"))
        self.assertIn("nude", safety.EDIT_NEGATIVE.lower())  # the shared negative keeps the nudity terms

    def test_the_users_own_words_go_in_front(self):
        self.assertEqual(identity.prompt_with_user_words("base", "red jacket"), "red jacket, base")
        self.assertEqual(identity.prompt_with_user_words("base", "  "), "base")

    def test_sources_have_no_control_characters(self):  # a heredoc once turned \b into a backspace in a regex
        for mod in (identity,):
            text = Path(mod.__file__).read_text(encoding="utf-8")
            self.assertEqual([c for c in text if ord(c) < 32 and c not in "\n\t"], [])
        for g in identity.GENRES:
            self.assertEqual([c for c in g.rx.pattern if ord(c) < 32], [], g.key)


def box(x, w=80):
    return photoedit.Face(x, 40, w, w, 0.9)


class WhichFace(unittest.TestCase):
    """«я слева», «третий слева», «справа я», «2»: which of the people on the photo is the sender."""

    def test_the_sender_says_where_they_stand(self):
        cases = {
            "я слева": ("L", 1), "Я справа": ("R", 1), "справа я": ("R", 1), "слева — это я": ("L", 1),
            "сделай 4 фото в жанрах, я слева": ("L", 1), "я стою справа": ("R", 1), "я крайний справа": ("R", 1),
            "я третий слева": ("L", 3), "я 3-й слева": ("L", 3), "я второй справа": ("R", 2), "я третий по счёту слева": ("L", 3),
            "я по центру": ("C", 0), "я в центре": ("C", 0), "я посередине": ("C", 0), "я средний": ("C", 0),
            "я левый": ("L", 1), "я правый": ("R", 1), "я вторая": ("L", 2), "я первый": ("L", 1),
        }
        for text, want in cases.items():
            self.assertEqual(identity.pick_spot(text), want, text)

    def test_ordinary_words_are_not_a_position(self):
        for text in ("сделай 4 фото меня в разных жанрах", "перекрась волосы в розовый", "я парень", "слева направо", "", "ёлка справа",
                     "поставь фон слева", "я хочу фон справа", "я хочу чтобы на фото было светло справа"):
            self.assertIsNone(identity.pick_spot(text), text)

    def test_a_number_or_a_bare_word_answers_the_question(self):
        for text, want in {"2": ("L", 2), "я 2": ("L", 2), "номер 3": ("L", 3), "№1": ("L", 1), "это я 2": ("L", 2), "слева": ("L", 1),
                           "справа": ("R", 1), "второй": ("L", 2), "третий слева": ("L", 3), "по центру": ("C", 0),
                           "я справа": ("R", 1), "0": None, "привет": None, "сделай 4 фото": None, "22": None}.items():
            self.assertEqual(identity.pick_answer(text), want, text)

    def test_the_face_is_picked_by_its_place_from_the_left(self):
        faces = [box(500), box(10), box(250)]  # the order in the list does not matter
        self.assertEqual(identity.pick_face(faces, ("L", 1)).x, 10)
        self.assertEqual(identity.pick_face(faces, ("L", 3)).x, 500)
        self.assertEqual(identity.pick_face(faces, ("R", 1)).x, 500)
        self.assertEqual(identity.pick_face(faces, ("R", 3)).x, 10)
        self.assertEqual(identity.pick_face(faces, ("C", 0)).x, 250)
        self.assertIsNone(identity.pick_face(faces, ("L", 4)))
        self.assertIsNone(identity.pick_face(faces, ("L", 0)))
        self.assertIsNone(identity.pick_face(faces[:2], ("C", 0)), "two people have no middle one")

    def test_the_spot_is_named_back_to_the_sender(self):
        self.assertEqual(identity.spot_phrase(("L", 3)), "я третий слева")
        self.assertEqual(identity.spot_phrase(("R", 1)), "я первый справа")
        self.assertEqual(identity.spot_phrase(("C", 0)), "я в центре")

    def test_the_numbered_photo_marks_every_face_and_keeps_the_size_for_small_photos(self):
        png = Pictures.textured((640, 360))
        out = identity.number_faces(png, [box(400), box(40)])
        self.assertEqual(Image.open(io.BytesIO(out)).size, (640, 360))
        a, b = photoedit.decode_rgb(png), photoedit.decode_rgb(out)
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(a[-20:, :], b[-20:, :]), "the picture outside the boxes is untouched")
        big = identity.number_faces(Pictures.textured((3000, 2000)), [box(100, 300)], max_side=1280)
        self.assertEqual(max(Image.open(io.BytesIO(big)).size), 1280)


class TwoPeople(unittest.TestCase):
    def test_requests_for_a_picture_of_two(self):
        for text in ("сделай его рядом со мной", "сделай нас вдвоём", "поставь его вместе со мной", "хочу нас вместе",
                     "сделай его рядом со мной в стиле киберпанк", "нас двоих на одном фото"):
            self.assertTrue(identity.wants_together(text), text)
        for text in ("перекрась волосы в розовый", "сделай 4 фото меня в разных жанрах", "повтори это фото со мной", ""):
            self.assertFalse(identity.wants_together(text), text)

    def test_his_face_on_my_look(self):
        for text in ("сделай его в моём образе", "сделай его в моей одежде", "преврати её в мои фото", "сделай его в таком же образе"):
            self.assertTrue(identity.wants_his_look(text), text)
        for text in ("сделай меня в моём образе", "сделай его рядом со мной", "перекрась волосы", "сделай его фон синим"):
            self.assertFalse(identity.wants_his_look(text), text)

    def test_the_other_person_stands_on_the_right_unless_told_otherwise(self):
        self.assertFalse(identity.other_on_left("сделай его рядом со мной"))
        self.assertTrue(identity.other_on_left("поставь его слева от меня"))
        self.assertFalse(identity.other_on_left("поставь его справа от меня"))

    def test_the_scene_follows_a_named_genre_and_stays_clothed(self):
        label, prompt, style = identity.pair_scene("сделай нас вдвоём в жанре нуар")
        self.assertIn("нуар", label)
        self.assertIn("two people", prompt)
        self.assertNotIn("{s}", prompt)
        self.assertEqual(style, "realistic")
        self.assertEqual(identity.pair_scene("сделай нас вдвоём в аниме")[2], "anime")
        label, prompt, style = identity.pair_scene("сделай нас вдвоём")
        self.assertEqual((label, style), ("вдвоём", "realistic"))
        for g in identity.GENRES:
            text = identity.pair_scene(g.label)[1]
            self.assertNotIn("{", text, g.key)
            self.assertTrue(safety.check_edit_request(text, restricted=False, faces_present=True).ok, g.key)
            self.assertIn("fully clothed", text)

    def test_the_bed_scene_is_two_clothed_adults_lying_together(self):
        for text in ("сделай её рядом со мной будто мы переспали", "сделай нас вдвоём, просто лежим на кровати",
                     "нас двоих в постели утром", "сделай его рядом со мной, мы проснулись вместе"):
            label, prompt, style = identity.pair_scene(text)
            self.assertEqual((label, style), ("вдвоём в постели", "realistic"), text)
            self.assertIn("lying side by side on a bed", prompt)
            self.assertIn("fully clothed", prompt)
            self.assertTrue(safety.check_edit_request(prompt, restricted=False, faces_present=True).ok)
            self.assertTrue(safety.check_edit_request(text, restricted=False, faces_present=True).ok, text)
        for word in ("nude", "naked", "topless", "underwear", "lingerie"):
            self.assertIn(word, identity.PAIR_NEGATIVE)
        # a named genre wins over the bed words, and a plain request stays a plain photo
        self.assertIn("нуар", identity.pair_scene("сделай нас вдвоём в постели в жанре нуар")[0])
        self.assertEqual(identity.pair_scene("сделай нас вдвоём")[0], "вдвоём")

    def test_the_bed_scene_does_not_open_anything_explicit(self):
        for text in ("сделай её рядом со мной голыми в постели", "нас двоих в постели без одежды", "мы вместе в кровати, порно",
                     "сделай её рядом со мной, секс на кровати", "нас вдвоём в постели, раздень её", "make it sex on a bed",
                     "после секса, голые", "сделай её рядом со мной как после секса"):  # the word itself is refused; «переспали» is not
            self.assertFalse(safety.check_edit_request(text, restricted=False, faces_present=True).ok, text)

    def test_owner_texts_that_guests_may_not_use_stay_recognised_for_guests(self):
        for text in ("это моя бывшая", "на фото знаменитость", "лицо как у Эммы Уотсон"):
            self.assertTrue(identity.other_person_claimed(text), text)


class Pictures(unittest.TestCase):
    @staticmethod
    def textured(size=(320, 240)):
        rng = np.random.default_rng(3)
        return photoedit.encode_png(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))

    def test_face_crop_is_square_and_works_at_the_border(self):
        png = self.textured()
        out = Image.open(io.BytesIO(identity.face_crop(png, ADULT_FACE)))
        self.assertEqual(out.size, (512, 512))
        edge = photoedit.Face(0, 0, 100, 100, 0.9)  # the face touches the corner: the crop is padded, not shifted or cut
        self.assertEqual(Image.open(io.BytesIO(identity.face_crop(png, edge, size=256))).size, (256, 256))

    def test_blanked_faces_lose_their_detail_and_the_rest_stays_untouched(self):
        png = self.textured()
        out = photoedit.decode_rgb(identity.blank_faces(png, [ADULT_FACE]))
        src = photoedit.decode_rgb(png)
        cx, cy = ADULT_FACE.x + ADULT_FACE.w // 2, ADULT_FACE.y + ADULT_FACE.h // 2
        inner = (slice(cy - 20, cy + 20), slice(cx - 20, cx + 20))
        self.assertLess(float(out[inner].std()), float(src[inner].std()) * 0.5)  # the noise of the face is smeared
        self.assertTrue(np.array_equal(out[:10, :10], src[:10, :10]))  # a corner far from the face is identical
        self.assertTrue(np.array_equal(out[-10:, -10:], src[-10:, -10:]))

    def test_nothing_to_blank_returns_the_same_picture(self):
        png = self.textured()
        self.assertEqual(identity.blank_faces(png, []), png)

    def test_aspect_follows_the_reference(self):
        self.assertEqual(identity.pick_aspect_for(1080, 1920), "portrait")
        self.assertEqual(identity.pick_aspect_for(1920, 1080), "landscape")
        self.assertEqual(identity.pick_aspect_for(1000, 1000), "square")


class MatcherWithoutModel(unittest.TestCase):
    def test_without_the_model_files_it_says_nothing_instead_of_failing(self):
        with tempfile.TemporaryDirectory() as td:
            m = identity.FaceMatcher(Path(td))
            self.assertFalse(m.available())
            self.assertIsNone(m.similarity(photo_png(), photo_png()))


class OwnerReference(unittest.TestCase):
    """The owner's stored face vectors: a best-of-all comparison, and silence when anything is missing."""

    def matcher(self, td: Path, embedding: np.ndarray | None):
        m = identity.FaceMatcher(td)
        m.available = lambda: True  # type: ignore[method-assign]
        m._load = lambda: None  # type: ignore[method-assign]
        m._embed = lambda png: embedding  # type: ignore[method-assign]

        class Rec:
            @staticmethod
            def match(a, b, kind):
                return float(np.dot(a.reshape(-1), b.reshape(-1)) / (np.linalg.norm(a) * np.linalg.norm(b)))

        m._rec = Rec()
        return m

    def test_the_closest_of_several_references_counts(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            np.save(td / "owner_sface.npy", np.array([1, 0, 0, 0], np.float32))
            np.save(td / "owner_sface_2.npy", np.array([0, 1, 0, 0], np.float32))
            np.save(td / "other.npy", np.array([0, 0, 1, 0], np.float32))  # not a reference
            m = self.matcher(td, np.array([0, 1, 0, 0], np.float32))
            self.assertEqual(len(identity.FaceMatcher.owner_refs(td / "owner_sface.npy")), 2)
            self.assertAlmostEqual(m.owner_similarity(b"x", td / "owner_sface.npy"), 1.0, places=5)
            m = self.matcher(td, np.array([0, 0, 1, 0], np.float32))
            self.assertAlmostEqual(m.owner_similarity(b"x", td / "owner_sface.npy"), 0.0, places=5)

    def test_no_reference_no_face_or_a_broken_file_means_not_the_owner(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            m = self.matcher(td, np.array([1, 0, 0, 0], np.float32))
            self.assertIsNone(m.owner_similarity(b"x", None))
            self.assertIsNone(m.owner_similarity(b"x", td / "missing.npy"))
            (td / "owner_sface.npy").write_bytes(b"not a numpy file")
            self.assertIsNone(m.owner_similarity(b"x", td / "owner_sface.npy"))
            np.save(td / "owner_sface.npy", np.array([1, 0, 0, 0], np.float32))
            self.assertIsNone(self.matcher(td, None).owner_similarity(b"x", td / "owner_sface.npy"))

    def test_a_reference_can_be_added_from_a_photo_and_the_photo_is_not_kept(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            m = self.matcher(td, np.array([0.5, 0.5, 0, 0], np.float32))
            self.assertTrue(m.add_owner_reference(b"x", td / "owner_sface_2.npy"))
            self.assertEqual(sorted(p.name for p in td.iterdir()), ["owner_sface_2.npy"])
            self.assertEqual(np.load(td / "owner_sface_2.npy").shape, (4,))
            self.assertFalse(self.matcher(td, None).add_owner_reference(b"x", td / "no.npy"))


class Graphs(unittest.TestCase):
    def test_one_face_plain_graph(self):
        g = identity.build_identity(**graph_args())
        self.assertEqual(dangling_refs(g), [])
        self.assertEqual(g["23"]["class_type"], "IPAdapterAdvanced")
        self.assertEqual(g["23"]["inputs"]["combine_embeds"], "concat")
        self.assertEqual(g["5"]["inputs"]["model"], ["23", 0])
        self.assertEqual(g["5"]["inputs"]["positive"], ["2", 0])
        self.assertEqual(g["23"]["inputs"]["image"], ["30", 0])
        self.assertNotIn("ImageBatch", {n["class_type"] for n in g.values()})
        self.assertNotIn("PA_Depth", {n["class_type"] for n in g.values()})
        self.assertEqual(g["7"]["class_type"], "SaveImage")
        self.assertEqual(g["21"]["inputs"]["ipadapter_file"], identity.IPADAPTER_FACE)
        self.assertEqual(g["22"]["inputs"]["clip_name"], identity.CLIP_VISION)

    def test_several_photos_are_batched_and_averaged(self):
        g = identity.build_identity(**graph_args(faces=["a.png", "b.png", "c.png"]))
        self.assertEqual(dangling_refs(g), [])
        self.assertEqual([n["class_type"] for k, n in g.items() if k in ("30", "31", "32")], ["LoadImage"] * 3)
        self.assertEqual(g["23"]["inputs"]["combine_embeds"], "average")
        self.assertEqual(g["23"]["inputs"]["image"], ["42", 0])
        self.assertEqual(g["42"]["inputs"]["image1"], ["41", 0])

    def test_clip_skip_adds_the_layer_node_and_rewires_the_encoders(self):
        g = identity.build_identity(**graph_args(clip_skip=2))
        self.assertEqual(g["8"]["inputs"]["stop_at_clip_layer"], -2)
        self.assertEqual(g["2"]["inputs"]["clip"], ["8", 0])
        self.assertEqual(g["3"]["inputs"]["clip"], ["8", 0])
        self.assertEqual(dangling_refs(g), [])

    def test_reference_adds_depth_pose_and_a_second_adapter(self):
        g = identity.build_identity(**graph_args(reference={"image": "ref.png"}))
        self.assertEqual(dangling_refs(g), [])
        kinds = {n["class_type"] for n in g.values()}
        self.assertTrue({"PA_Depth", "ControlNetLoader", "ControlNetApplyAdvanced", "ImageScale"} <= kinds)
        self.assertEqual(g["5"]["inputs"]["model"], ["52", 0])  # the clothes/background adapter sits on top of the face adapter
        self.assertEqual(g["52"]["inputs"]["model"], ["23", 0])
        self.assertEqual(g["5"]["inputs"]["positive"], ["56", 0])
        self.assertEqual(g["5"]["inputs"]["negative"], ["56", 1])
        self.assertEqual(g["50"]["inputs"]["image"], "ref.png")
        self.assertEqual(g["53"]["inputs"]["width"], 832)
        self.assertEqual(g["55"]["inputs"]["control_net_name"], identity.CONTROLNET_DEPTH)
        # the face adapter never looks at the reference: it is fed by the sender's node only
        self.assertEqual(g["23"]["inputs"]["image"], ["30", 0])

    def test_reference_without_the_plain_adapter_follows_the_pose_only(self):
        g = identity.build_identity(**graph_args(reference={"image": "ref.png", "ip": False}))
        self.assertEqual(dangling_refs(g), [])
        self.assertNotIn("52", g)
        self.assertEqual(g["5"]["inputs"]["model"], ["23", 0])
        self.assertEqual(g["5"]["inputs"]["positive"], ["56", 0])

    @staticmethod
    def pair_args(**kw):
        base = graph_args(width=1216, height=832)
        base.pop("faces")
        base.update(face_a="me.png", face_b="him.png")
        base.update(kw)
        return base

    def test_two_people_get_two_adapters_each_on_its_own_side(self):
        g = identity.build_together(**self.pair_args())
        self.assertEqual(dangling_refs(g), [])
        self.assertEqual(g["23"]["inputs"]["image"], ["30", 0])  # the sender
        self.assertEqual(g["24"]["inputs"]["image"], ["31", 0])  # the other person
        self.assertEqual(g["24"]["inputs"]["model"], ["23", 0])  # chained
        self.assertEqual(g["5"]["inputs"]["model"], ["24", 0])
        self.assertEqual(g["23"]["inputs"]["attn_mask"], ["42", 0])  # left half
        self.assertEqual(g["24"]["inputs"]["attn_mask"], ["44", 0])  # right half
        self.assertEqual(g["30"]["inputs"]["image"], "me.png")
        self.assertEqual(g["31"]["inputs"]["image"], "him.png")
        self.assertEqual(g["21"]["inputs"]["ipadapter_file"], identity.IPADAPTER_FACE)
        self.assertEqual({g["23"]["inputs"]["weight"], g["24"]["inputs"]["weight"]}, {0.85})
        # the masks: both halves reach past the middle a little, so no gap is left in the centre
        left, right = g["41"]["inputs"]["width"], g["43"]["inputs"]["width"]
        self.assertGreater(left + right, 1216)
        self.assertEqual(g["44"]["inputs"]["x"], 1216 - right)
        self.assertEqual(g["42"]["inputs"]["x"], 0)
        self.assertEqual(g["40"]["inputs"]["value"], 0.0)
        self.assertEqual(g["7"]["class_type"], "SaveImage")
        self.assertNotIn("PA_Depth", {n["class_type"] for n in g.values()})

    def test_the_other_person_can_stand_on_the_left(self):
        g = identity.build_together(**self.pair_args(b_left=True))
        self.assertEqual(g["23"]["inputs"]["attn_mask"], ["44", 0])  # the sender: right half
        self.assertEqual(g["24"]["inputs"]["attn_mask"], ["42", 0])  # the other: left half
        self.assertEqual(g["23"]["inputs"]["image"], ["30", 0])

    def test_clip_skip_and_sampler_settings_reach_the_pair_graph(self):
        g = identity.build_together(**self.pair_args(clip_skip=2, seed=9, weight=1.0))
        self.assertEqual(g["2"]["inputs"]["clip"], ["8", 0])
        self.assertEqual(g["5"]["inputs"]["seed"], 9)
        self.assertEqual(g["23"]["inputs"]["weight"], 1.0)
        self.assertEqual(dangling_refs(g), [])

    def test_weights_and_seed_reach_the_graph(self):
        g = identity.build_identity(**graph_args(weight=1.05, seed=77, steps=30, cfg=4.5, width=1216, height=832))
        self.assertEqual(g["23"]["inputs"]["weight"], 1.05)
        self.assertEqual(g["5"]["inputs"]["seed"], 77)
        self.assertEqual((g["4"]["inputs"]["width"], g["4"]["inputs"]["height"]), (1216, 832))


class FakeComfyCfg:
    def __init__(self, folder: Path):
        self.cfg = SimpleNamespace(models_dir=folder, comfy_url="http://127.0.0.1:9")  # nothing listens there


class Installed(unittest.TestCase):
    def test_missing_models_are_listed_and_a_full_set_is_ready(self):
        run = asyncio.run
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            comfy = FakeComfyCfg(root)
            miss = run(identity.missing(comfy))
            self.assertEqual(len(miss), 2)
            self.assertTrue(any(identity.IPADAPTER_FACE in m for m in miss))
            self.assertTrue(any(identity.CLIP_VISION in m for m in miss))
            miss = run(identity.missing(comfy, reference=True))
            self.assertTrue(any(identity.CONTROLNET_DEPTH in m for m in miss))
            self.assertTrue(any("depth-anything-v2-small" in m for m in miss))
            self.assertFalse(any(identity.IPADAPTER_PLUS in m for m in miss))  # the plain adapter is optional
            for sub, name in (("ipadapter", identity.IPADAPTER_FACE), ("clip_vision", identity.CLIP_VISION),
                              ("controlnet", identity.CONTROLNET_DEPTH), ("depth/depth-anything-v2-small", "model.safetensors")):
                (root / sub).mkdir(parents=True, exist_ok=True)
                (root / sub / name).write_bytes(b"x")
            self.assertEqual(run(identity.missing(comfy, reference=True)), [])


if __name__ == "__main__":
    unittest.main()
