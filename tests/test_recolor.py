"""Colour transfer: the colour words, and that the shading survives while the colour is replaced."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from assistant import photoedit, recolor as rc


def hue_red(px) -> float:
    r, g, b = (float(c) for c in px)
    return r - max(g, b)


class ColourWords(unittest.TestCase):
    def test_plain_words_and_modifiers(self):
        self.assertEqual(rc.resolve_colour("red"), rc.COLOURS["red"])
        self.assertEqual(rc.resolve_colour("Bright Pink!"), rc.COLOURS["pink"])
        self.assertEqual(rc.resolve_colour("light blue"), rc.COLOURS["light blue"])
        self.assertEqual(rc.resolve_colour("#C81C24"), (200, 28, 36))
        dark, plain = rc.resolve_colour("dark green"), rc.COLOURS["green"]
        self.assertTrue(all(d < p for d, p in zip(dark, plain)))
        pale, plain = rc.resolve_colour("pale pink"), rc.COLOURS["pink"]
        self.assertTrue(all(p >= q for p, q in zip(pale, plain)))
        self.assertEqual(rc.resolve_colour("platinum blonde"), rc.COLOURS["platinum"])

    def test_anything_that_is_not_one_plain_colour_is_none(self):
        for text in ("", None, "rainbow", "ombre", "red and blue", "pink blue green", "sparkly unicorn"):
            self.assertIsNone(rc.resolve_colour(text), text)

    def test_the_colour_named_in_the_request(self):
        cases = {
            "перекрась волосы в розовый": "pink", "сделай худи красным": "red", "хочу голубые глаза": "sky blue",
            "покрась диван в зелёный": "green", "в чёрный цвет": "black", "paint the sofa light blue": "light blue",
            "light blue sofa": "light blue", "make it blue": "blue",
        }
        for text, name in cases.items():
            self.assertEqual(rc.colour_from_text(text), rc.resolve_colour(name), text)
        self.assertEqual(rc.colour_from_text("светло-розовый"), rc.resolve_colour("light pink"))
        self.assertEqual(rc.colour_from_text("тёмно-зелёный"), rc.resolve_colour("dark green"))

    def test_two_colours_or_none_in_the_request(self):
        for text in ("red and blue", "сделай красный и синий", "сделай ярче", "убери кружку"):
            self.assertIsNone(rc.colour_from_text(text), text)

    def test_russian_words_are_matched_by_ending_only(self):
        self.assertIsNone(rc.colour_from_text("добавь сердце"))  # "сер" inside "сердце"
        self.assertIsNone(rc.colour_from_text("белка на дереве"))

    def test_the_plan_colour_beats_the_old_colour_in_the_request(self):
        self.assertEqual(rc.target_colour("blue", "перекрась красную куртку в синюю"), rc.COLOURS["blue"])
        self.assertEqual(rc.target_colour("", "перекрась волосы в красный"), rc.COLOURS["red"])
        self.assertIsNone(rc.target_colour("", "перекрась красную куртку в синюю"))  # two colours, no plan colour

    def test_patterns_are_left_to_the_inpainter(self):
        for text in ("сделай волосы красными с омбре", "rainbow hair", "pink hair with blue highlights", "в красную полоску",
                     "голубые кончики", "gradient from red to black"):
            self.assertIsNone(rc.target_colour("red", text), text)
        self.assertIsNone(rc.target_colour("rainbow", "перекрась волосы"))

    def test_the_source_has_no_control_characters(self):  # a heredoc once turned \b into a backspace in this file
        text = (Path(rc.__file__)).read_text(encoding="utf-8")
        self.assertEqual([c for c in text if ord(c) < 32 and c not in "\n\t"], [])


class Colorize(unittest.TestCase):
    @staticmethod
    def shaded(size=(80, 60)):
        """A grey 'garment' with a light gradient (folds) on a blue background."""
        w, h = size
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (40, 120, 200)
        ramp = np.linspace(70, 190, w // 2).astype(np.uint8)
        img[:, w // 4: w // 4 + w // 2] = ramp[None, :, None]
        mask = np.zeros((h, w), np.uint8)
        mask[:, w // 4: w // 4 + w // 2] = 255
        return img, mask

    def test_grey_becomes_red_and_keeps_its_shading(self):
        img, mask = self.shaded()
        out = rc.colorize(img, mask, rc.COLOURS["red"])
        inside = out[:, 22:58]
        self.assertTrue(np.mean([hue_red(p) for p in inside.reshape(-1, 3)]) > 40)  # red, not grey
        lum_in = img[:, 22:58].astype(float).mean(axis=2).mean(axis=0)
        lum_out = inside.astype(float).mean(axis=2).mean(axis=0)
        self.assertGreater(np.corrcoef(lum_in, lum_out)[0, 1], 0.97)  # the folds and the light are still there

    def test_nothing_changes_outside_the_mask(self):
        img, mask = self.shaded()
        out = rc.colorize(img, mask, rc.COLOURS["green"])
        self.assertTrue((out[:, :14] == img[:, :14]).all() and (out[:, 66:] == img[:, 66:]).all())

    def test_black_hair_can_become_light(self):
        img = np.full((40, 40, 3), 25, np.uint8)
        mask = np.full((40, 40), 255, np.uint8)
        out = rc.colorize(img, mask, rc.COLOURS["blonde"])
        self.assertGreater(out.astype(float).mean(), 90)
        self.assertGreater(out[..., 0].mean(), out[..., 2].mean() + 20)  # warm

    def test_a_small_follow_keeps_dark_pixels_dark(self):
        img = np.full((40, 40, 3), 30, np.uint8)
        mask = np.full((40, 40), 255, np.uint8)
        dark = rc.colorize(img, mask, rc.COLOURS["light blue"], follow=0.3).astype(float).mean()
        bright = rc.colorize(img, mask, rc.COLOURS["light blue"]).astype(float).mean()
        self.assertLess(dark, bright - 30)

    def test_an_empty_mask_returns_a_copy(self):
        img, _ = self.shaded()
        out = rc.colorize(img, np.zeros(img.shape[:2], np.uint8), rc.COLOURS["red"])
        self.assertTrue((out == img).all())
        self.assertIsNot(out, img)

    def test_mask_may_be_zero_to_one(self):
        img, mask = self.shaded()
        a = rc.colorize(img, mask, rc.COLOURS["red"])
        b = rc.colorize(img, (mask > 0).astype(np.float32), rc.COLOURS["red"])
        self.assertTrue((a == b).all())

    def test_apply_works_on_png_bytes_of_another_mask_size(self):
        img, mask = self.shaded()
        src = photoedit.encode_png(img)
        small = Image.fromarray(mask).resize((40, 30), Image.NEAREST)
        buf = io.BytesIO()
        small.save(buf, "PNG")
        out = photoedit.decode_rgb(rc.apply(src, buf.getvalue(), rc.COLOURS["red"]))
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(hue_red(out[30, 40]) > 40)
        self.assertTrue((out[30, 5] == img[30, 5]).all())


if __name__ == "__main__":
    unittest.main()
