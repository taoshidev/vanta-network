"""
Address and ID formats: synthetic hotkeys are "<entity>_<id>" with the id a canonical non-negative ASCII
integer; Hyperliquid/EVM addresses and client_ref values match their whole pattern, with nothing after it.
"""
import re
import unittest

from entity_management.entity_manager import EntityManager
from entity_management.entity_utils import is_synthetic_hotkey, parse_synthetic_hotkey
from vali_objects.vali_config import ValiConfig

ADDRESS = "0x" + "a1" * 20


class TestSyntheticHotkeyFormat(unittest.TestCase):

    def test_canonical_ids_parse(self):
        for hotkey, expected in (("entity_0", ("entity", 0)), ("entity_42", ("entity", 42)),
                                 ("my_entity_7", ("my_entity", 7))):
            with self.subTest(hotkey=hotkey):
                self.assertTrue(is_synthetic_hotkey(hotkey))
                self.assertEqual(parse_synthetic_hotkey(hotkey), expected)

    def test_other_id_forms_do_not_parse(self):
        for hotkey in ("entity_+1", "entity_ 1", "entity_1 ", "entity_01", "entity_-1", "entity_1_0x",
                       "entity_٣", "entity_1\n", "_1", "entity_", "entity", "", None, 5):
            with self.subTest(hotkey=hotkey):
                self.assertFalse(is_synthetic_hotkey(hotkey))
                self.assertEqual(parse_synthetic_hotkey(hotkey), (None, None))


class TestAddressFormat(unittest.TestCase):

    def test_hl_address_matches_the_whole_value(self):
        self.assertTrue(re.match(ValiConfig.HL_ADDRESS_REGEX, ADDRESS))
        for value in (ADDRESS + "\n", ADDRESS + " ", " " + ADDRESS, ADDRESS[:-1], ADDRESS + "0"):
            with self.subTest(value=value):
                self.assertIsNone(re.match(ValiConfig.HL_ADDRESS_REGEX, value))

    def test_client_ref_matches_the_whole_value(self):
        normalize = EntityManager._normalize_client_ref
        self.assertEqual(normalize("Ref-1"), "ref-1")
        self.assertIsNone(normalize("ref\nx"))
        self.assertIsNone(normalize("ref/1"))


if __name__ == "__main__":
    unittest.main()
