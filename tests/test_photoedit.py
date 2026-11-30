"""Photo intake, face/age report, mask clean-up and the edit plan: pure functions, no GPU, no network."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from assistant import photoedit as pe

ROOT = Path(__file__).resolve().parent.parent


def png_of(size=(320, 240), color=(120, 160, 200), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


def mask_png(size, boxes) -> bytes:
    """White rectangles on black; boxes = [(x0, y0, x1, y1)]."""
    m = np.zeros((size[1], size[0]), np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = 255
    return pe.encode_png(m)


def mask_array(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("L"))


class Intake(unittest.TestCase):
    def test_plain_png_passes_through_with_its_size(self):
        r = pe.load_image(png_of((320, 240)))
        self.assertEqual((r.width, r.height, r.resized), (320, 240, False))
        self.assertEqual(Image.open(io.BytesIO(r.png)).size, (320, 240))

    def test_big_photo_is_scaled_down_keeping_the_aspect(self):
        r = pe.load_image(png_of((3000, 2000)))
        self.assertTrue(r.resized)
        self.assertEqual(max(r.width, r.height), pe.MAX_SIDE)
        self.assertAlmostEqual(r.width / r.height, 1.5, places=2)

    def test_transparency_goes_onto_white_not_black(self):
        r = pe.load_image(png_of((200, 200), (255, 0, 0, 0), "RGBA"))
        px = Image.open(io.BytesIO(r.png)).getpixel((10, 10))
        self.assertEqual(px, (255, 255, 255))

    def test_exif_rotation_is_applied(self):
        im = Image.new("RGB", (300, 200), "green")
        exif = Image.Exif()
        exif[274] = 6  # the phone was held upright: rotate 90° clockwise to view
        buf = io.BytesIO()
        im.save(buf, "JPEG", exif=exif)
        r = pe.load_image(buf.getvalue())
        self.assertEqual((r.width, r.height), (200, 300))

    def test_garbage_empty_tiny_and_oversized_are_refused(self):
        for data in (b"", b"definitely not an image", png_of((50, 50)), b"x" * (pe.MAX_BYTES + 1)):
            with self.assertRaises(pe.BadImage, msg=f"{len(data)} bytes"):
                pe.load_image(data)

    def test_decompression_bomb_is_refused_before_decoding(self):
        old = pe.MAX_PIXELS
        pe.MAX_PIXELS = 1000
        try:
            with self.assertRaises(pe.BadImage):
                pe.load_image(png_of((200, 200)))
        finally:
            pe.MAX_PIXELS = old


class Report(unittest.TestCase):
    def face(self, minor=0.0, size=120):
        return pe.Face(10, 10, size, size, 0.9, minor, size >= pe.MIN_FACE_PX)

    def test_one_adult_face_is_not_restricted(self):
        r = pe.FaceReport([self.face(0.05)])
        self.assertFalse(r.restricted)
        self.assertFalse(r.minor_likely)
        self.assertEqual(r.reason, "")

    def test_a_likely_minor_restricts(self):
        r = pe.FaceReport([self.face(0.05), self.face(pe.MINOR_THRESHOLD)])
        self.assertTrue(r.minor_likely)
        self.assertTrue(r.restricted)
        self.assertIn("ребён", r.reason)

    def test_no_face_a_tiny_face_or_a_failed_check_all_restrict(self):
        self.assertTrue(pe.FaceReport([]).restricted)
        self.assertTrue(pe.FaceReport([self.face(0.0, size=pe.MIN_FACE_PX - 1)]).restricted)
        broken = pe.FaceReport(ok=False, error="boom")
        self.assertTrue(broken.restricted)
        self.assertIn("boom", broken.reason)

    def test_face_fence_covers_the_face_not_the_corners(self):
        m = pe.face_protect((200, 200), [pe.Face(60, 60, 80, 80, 0.9)])
        self.assertEqual(m[100, 100], 255)
        self.assertEqual(m[0, 0], 0)
        self.assertEqual(m[199, 199], 0)

    def test_eye_mask_uses_landmarks_and_stays_off_the_rest_of_the_face(self):
        f = pe.Face(60, 40, 100, 120, 0.9, eyes=((90.0, 80.0), (130.0, 80.0)))
        raw = pe.eye_mask((220, 200), [f], "glasses")
        self.assertIsNotNone(raw)
        m = mask_array(raw)
        self.assertEqual(m[80, 90], 255)
        self.assertEqual(m[80, 110], 255)  # the bridge
        self.assertEqual(m[140, 110], 0)  # mouth area
        self.assertEqual(m[5, 5], 0)
        irises = mask_array(pe.eye_mask((220, 200), [f], "irises"))
        self.assertLess(irises.mean(), m.mean())
        self.assertIsNone(pe.eye_mask((220, 200), [pe.Face(1, 1, 50, 50, 0.9)]))

    def test_iris_mask_snaps_to_the_dark_disc_and_leaves_the_white_alone(self):
        import cv2
        img = np.full((300, 400, 3), (200, 160, 140), np.uint8)  # skin
        for cx, cy in ((153, 148), (246, 153)):  # real iris centres, the landmarks below are a few pixels off
            cv2.ellipse(img, (cx, cy), (32, 14), 0, 0, 360, (235, 235, 235), -1)
            cv2.circle(img, (cx, cy), 10, (70, 90, 60), -1)
            cv2.circle(img, (cx, cy), 4, (10, 10, 10), -1)
            cv2.circle(img, (cx - 3, cy - 3), 2, (250, 250, 250), -1)  # a catchlight
        f = pe.Face(100, 100, 200, 100, 0.9, eyes=((150.0, 151.0), (250.0, 150.0)))
        m = mask_array(pe.eye_mask((400, 300), [f], "irises", image=pe.encode_png(img)))
        self.assertTrue(m[148, 153] == 255 and m[153, 246] == 255)
        self.assertTrue(m[148, 153 + 22] == 0 and m[153, 246 - 22] == 0)  # the white of the eye stays
        self.assertEqual(m[148 - 3, 153 - 3], 255)  # the catchlight is inside the iris
        plain = mask_array(pe.eye_mask((400, 300), [f], "irises"))  # without the picture: circles on the landmarks
        self.assertEqual(plain[151, 150], 255)

    def test_glasses_and_eye_words(self):
        self.assertTrue(pe.GLASSES_RX.search("wearing black sunglasses"))
        self.assertFalse(pe.GLASSES_RX.search("a glass of water"))
        self.assertTrue(pe.EYE_COLOUR_RX.search("eyes"))
        self.assertFalse(pe.EYE_COLOUR_RX.search("eyebrows"))


class Masks(unittest.TestCase):
    SIZE = (400, 300)

    def fin(self, boxes, **kw):
        return pe.finalize_mask(mask_png(self.SIZE, boxes), self.SIZE, **kw)

    def test_target_is_found_and_grown(self):
        plain = self.fin([(100, 100, 200, 200)])
        grown = self.fin([(100, 100, 200, 200)], grow_px=10)
        self.assertTrue(plain.ok and grown.ok)
        self.assertGreater(grown.coverage, plain.coverage)
        self.assertAlmostEqual(plain.found, 100 * 100 / (400 * 300), delta=0.002)

    def test_empty_mask_means_not_found(self):
        r = self.fin([])
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "not_found")

    def test_specks_are_dropped_but_the_main_piece_stays(self):
        r = self.fin([(100, 100, 200, 200), (10, 10, 13, 13)])
        m = mask_array(r.png)
        self.assertEqual(m[150, 150], 255)
        self.assertEqual(m[11, 11], 0)

    def test_two_small_pieces_of_the_same_size_both_stay(self):  # the two irises of a small face
        r = self.fin([(100, 100, 118, 118), (160, 100, 178, 118)], min_found=0.0002)
        m = mask_array(r.png)
        self.assertEqual((m[109, 109], m[109, 169]), (255, 255))

    def test_closing_fills_gaps_in_the_object_but_not_big_holes(self):
        boxes = [(100, 100, 300, 110), (100, 118, 300, 200), (100, 100, 108, 200), (292, 100, 300, 200)]  # 8 px gap
        self.assertEqual(mask_array(self.fin(boxes).png)[114, 200], 0)
        closed = mask_array(self.fin(boxes, close_frac=0.04).png)
        self.assertEqual(closed[114, 200], 255)
        ring = [(100, 100, 300, 130), (100, 170, 300, 200), (100, 100, 130, 200), (270, 100, 300, 200)]  # 40 px hole
        self.assertEqual(mask_array(self.fin(ring, close_frac=0.04).png)[150, 200], 0)

    def test_small_islands_inside_the_object_are_filled_when_closing(self):
        boxes = [(100, 100, 300, 200)]
        png = mask_png(self.SIZE, boxes)
        holed = np.asarray(Image.open(io.BytesIO(png)).convert("L")).copy()
        holed[140:146, 190:196] = 0   # a dark patch the text-mask skipped
        holed[120:170, 220:280] = 0   # a cushion: too big to be a patch
        buf = io.BytesIO()
        Image.fromarray(holed).save(buf, "PNG")
        m = mask_array(pe.finalize_mask(buf.getvalue(), self.SIZE, close_frac=0.001).png)
        self.assertEqual((m[143, 192], m[140, 250]), (255, 0))
        plain = mask_array(pe.finalize_mask(buf.getvalue(), self.SIZE).png)
        self.assertEqual(plain[143, 192], 0)

    def test_invert_repaints_everything_except_the_target(self):
        r = self.fin([(100, 50, 300, 300)], invert=True)
        m = mask_array(r.png)
        self.assertEqual(m[150, 200], 0)
        self.assertEqual(m[150, 5], 255)

    def test_protect_keeps_pixels_untouched(self):
        fence = np.zeros((300, 400), np.uint8)
        fence[120:160, 120:160] = 255
        r = self.fin([(100, 100, 200, 200)], protect=fence)
        m = mask_array(r.png)
        self.assertEqual(m[140, 140], 0)
        self.assertEqual(m[190, 190], 255)

    def test_protect_that_swallows_the_target_leaves_nothing(self):
        fence = np.full((300, 400), 255, np.uint8)
        r = self.fin([(100, 100, 200, 200)], protect=fence)
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "nothing_left")

    def test_nearly_everything_selected_is_too_large_unless_inverted(self):
        r = self.fin([(0, 0, 400, 290)])
        self.assertFalse(r.ok)
        self.assertEqual(r.reason, "too_large")

    def test_whole_picture_for_restyle(self):
        r = pe.finalize_mask(None, self.SIZE, whole=True)
        self.assertTrue(r.ok)
        self.assertEqual(r.coverage, 1.0)
        self.assertTrue((mask_array(r.png) == 255).all())

    def test_mask_of_another_resolution_is_resized(self):
        r = pe.finalize_mask(mask_png((100, 75), [(25, 25, 50, 50)]), self.SIZE)
        self.assertTrue(r.ok)
        self.assertEqual(mask_array(r.png).shape, (300, 400))


class Spec(unittest.TestCase):
    def test_a_normal_plan(self):
        s = pe.parse_spec({"edit": True, "kind": "recolor", "target": "hair", "prompt": "bright pink hair", "grow": "small"})
        self.assertEqual((s.kind, s.target, s.grow, s.style, s.invert), ("recolor", "hair", "small", "realistic", False))
        self.assertEqual(s.params["denoise"], pe.KIND_PARAMS["recolor"]["denoise"])
        self.assertFalse(s.face_part)

    def test_not_an_edit_and_forbidden_plans(self):
        self.assertFalse(pe.parse_spec({"edit": False}).edit)
        s = pe.parse_spec({"edit": True, "allowed": False, "reason": "нельзя"})
        self.assertFalse(s.allowed)
        self.assertEqual(s.reason, "нельзя")

    def test_background_always_inverts_and_defaults_to_the_person(self):
        s = pe.parse_spec({"kind": "background", "target": "", "prompt": "a beach"})
        self.assertTrue(s.invert)
        self.assertEqual(s.target, "person")

    def test_style_needs_no_target_and_anime_is_recognised(self):
        s = pe.parse_spec({"kind": "style", "prompt": "anime style", "style": "Anime", "invert": True})
        self.assertEqual((s.target, s.style, s.invert), ("", "anime", False))

    def test_hair_is_a_hairstyle_and_remove_may_have_no_prompt(self):
        self.assertEqual(pe.parse_spec({"kind": "hair", "target": "hair", "prompt": "short bob"}).kind, "hairstyle")
        self.assertEqual(pe.parse_spec({"kind": "remove", "target": "car"}).kind, "remove")

    def test_unusable_plans_are_rejected(self):
        for bad in (None, "text", [], {"kind": "teleport", "target": "x", "prompt": "y"}, {"kind": "clothes", "prompt": "a coat"},
                    {"kind": "clothes", "target": "shirt"}, {"kind": "clothes", "target": "рубашка", "prompt": "a coat"}):
            self.assertIsNone(pe.parse_spec(bad), bad)

    def test_target_is_cleaned_to_plain_english_words(self):
        s = pe.parse_spec({"kind": "clothes", "target": "Shirt . Jacket<script>", "prompt": "a coat"})
        self.assertEqual(s.target, "shirt . jacket script")

    def test_unknown_grow_is_ignored_and_face_parts_are_detected(self):
        s = pe.parse_spec({"kind": "add", "target": "eyes", "prompt": "sunglasses", "grow": "gigantic"})
        self.assertEqual(s.grow, "")
        self.assertTrue(s.face_part)
        self.assertTrue(pe.parse_spec({"kind": "recolor", "target": "beard", "prompt": "grey beard"}).face_part)
        self.assertFalse(pe.parse_spec({"kind": "recolor", "target": "hair", "prompt": "red"}).face_part)

    def test_negations_leave_the_prompt_and_go_to_the_negative(self):
        # "no mug" in a positive prompt makes the model draw a mug
        s = pe.parse_spec({"kind": "remove", "target": "cup . mug", "prompt": "empty table, clean surface, no mug, without a napkin",
                           "negative": "blur"})
        self.assertEqual(s.prompt, "empty table, clean surface")
        # what was removed must not come back, and no other object may grow in its place
        self.assertEqual(s.negative, f"blur, mug, napkin, cup, mug, {pe.REMOVE_NEGATIVE}")

    def test_removing_without_any_description_still_gets_a_prompt(self):
        s = pe.parse_spec({"kind": "remove", "target": "car", "prompt": "no car"})
        self.assertTrue(s.prompt)
        self.assertNotIn("no ", s.prompt)
        self.assertIn("car", s.negative)

    def test_a_prompt_made_only_of_negations_is_kept_for_other_kinds(self):
        self.assertEqual(pe.parse_spec({"kind": "clothes", "target": "shirt", "prompt": "no sleeves"}).prompt, "no sleeves")

    def test_colour_changes_are_weighted_up(self):
        s = pe.parse_spec({"kind": "recolor", "target": "hoodie", "prompt": "a bright red hoodie, soft fabric"})
        self.assertEqual(s.positive(), "(a bright red hoodie:1.3), soft fabric")
        self.assertEqual(pe.parse_spec({"kind": "add", "target": "hair", "prompt": "a black hat"}).positive(), "a black hat")
        self.assertEqual(pe.parse_spec({"kind": "recolor", "target": "hair", "prompt": "(pink hair:1.2)"}).positive(), "(pink hair:1.2)")

    def test_every_kind_has_parameters(self):
        self.assertEqual(set(pe.EDIT_KINDS), set(pe.KIND_PARAMS))
        for k, p in pe.KIND_PARAMS.items():
            self.assertTrue(0.3 <= p["denoise"] <= 1.0, k)


class FaceModels(unittest.TestCase):
    """The real detector and age model on CPU (skipped when the models were not downloaded)."""

    @classmethod
    def setUpClass(cls):
        cls.fa = pe.FaceAge(ROOT / "models" / "faces")
        if not cls.fa.available():
            raise unittest.SkipTest("models/faces is empty (run tools/download_models.py)")

    def test_blank_picture_has_no_faces_and_is_restricted(self):
        r = self.fa.analyze(png_of((480, 480)))
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.faces, [])
        self.assertTrue(r.restricted)

    def test_broken_input_never_raises_and_fails_closed(self):
        r = self.fa.analyze(b"garbage")
        self.assertFalse(r.ok)
        self.assertTrue(r.restricted)


if __name__ == "__main__":
    unittest.main()
