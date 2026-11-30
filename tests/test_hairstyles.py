import unittest

from assistant import hairstyles as H
from assistant.photoedit import EditSpec


def plan(request, kind="hairstyle", target="hair", prompt="braided hair", colour=""):
    return H.apply(EditSpec(kind=kind, target=target, prompt=prompt, colour=colour), request)


class CatalogMatchTests(unittest.TestCase):
    def test_every_entry_has_prompt_negative_and_valid_grow(self):
        keys = set()
        for st in H.CATALOG:
            self.assertNotIn(st.key, keys)
            keys.add(st.key)
            self.assertTrue(st.prompt and st.negative, st.key)
            self.assertIn(st.grow, H.GROW, st.key)

    def test_requests_find_their_style(self):
        cases = {
            "ДА СДЕЛАЙ ЕМУ КОСЫ": "braids", "сделай косичку": "braid_single", "сделай косу": "braid_single",
            "две косы": "two_braids", "афрокосы": "box_braids", "колоски": "cornrows", "француженская коса": "french_braid",
            "рыбий хвост": "fishtail", "дреды": "dreads", "пучок": "bun", "хвост": "ponytail", "сделай лысым": "bald",
            "ёжик": "buzz", "андеркат": "undercut", "ирокез": "mohawk", "маллет": "mullet", "каре": "bob",
            "короткая стрижка": "short", "длинные волосы": "long", "кудрявые": "curly", "волнистые": "wavy",
            "выпрями волосы": "straight", "чёлку": "bangs", "растрёпанные": "messy", "зачёс назад": "slick",
            "распусти волосы": "hair_down",
        }
        for text, key in cases.items():
            st = H.find_style(text)
            self.assertIsNotNone(st, text)
            self.assertEqual(st.key, key, text)

    def test_no_style_for_other_requests(self):
        for text in ("перекрась диван в синий", "сделай фон на пляже", "добавь очки", "", "привет"):
            self.assertIsNone(H.find_style(text), text)


class ApplyTests(unittest.TestCase):
    def test_vague_braid_plan_becomes_a_concrete_one(self):
        s = plan("ДА СДЕЛАЙ ЕМУ КОСЫ")
        self.assertEqual((s.kind, s.target), ("hairstyle", "hair"))
        self.assertIn("two long braids", s.prompt)
        self.assertIn("one braid", s.negative)
        self.assertEqual(s.grow, "large")

    def test_model_filing_a_haircut_under_another_kind_is_fixed(self):
        s = plan("сделай каре", kind="recolor", prompt="bob", colour="")
        self.assertEqual(s.kind, "hairstyle")
        self.assertIn("bob haircut", s.prompt)

    def test_colour_next_to_a_style_is_kept(self):
        s = plan("розовые косы", kind="recolor", colour="pink")
        self.assertTrue(s.prompt.startswith("pink coloured two long braids"), s.prompt)

    def test_pure_recolour_stays_a_recolour(self):
        s = plan("перекрась косу в розовый", kind="recolor", colour="pink", prompt="pink hair, same hairstyle")
        self.assertEqual(s.kind, "recolor")
        self.assertEqual(s.prompt, "pink hair, same hairstyle")

    def test_non_hair_plans_are_untouched(self):
        s = plan("убери хвост собаке", kind="remove", target="dog tail")
        self.assertEqual((s.kind, s.prompt), ("remove", "braided hair"))
        s = plan("добавь собаке хвост", kind="add", target="dog")
        self.assertEqual(s.kind, "add")
        s = plan("надень куртку", kind="clothes", target="jacket")
        self.assertEqual(s.kind, "clothes")

    def test_blocked_or_not_an_edit_is_untouched(self):
        s = H.apply(EditSpec(edit=False), "сделай косы")
        self.assertFalse(s.edit)
        s = H.apply(EditSpec(allowed=False, reason="нельзя"), "сделай косы")
        self.assertFalse(s.allowed)

    def test_bald_uses_a_smaller_mask_and_blocks_hair(self):
        s = plan("сделай меня лысым")
        self.assertEqual(s.grow, "medium")
        self.assertIn("hair", s.negative)

    def test_negative_prompt_stays_within_the_limit(self):
        s = H.apply(EditSpec(kind="hairstyle", target="hair", prompt="x", negative="a" * 280), "сделай косы")
        self.assertLessEqual(len(s.negative), 300)


if __name__ == "__main__":
    unittest.main()
