import unittest

from internal_auth import is_valid_internal_api_key


class InternalApiKeyTests(unittest.TestCase):
    def test_matching_key_is_accepted(self):
        self.assertTrue(is_valid_internal_api_key("shared-secret", "shared-secret"))

    def test_missing_or_mismatched_key_is_rejected(self):
        self.assertFalse(is_valid_internal_api_key(None, "shared-secret"))
        self.assertFalse(is_valid_internal_api_key("wrong", "shared-secret"))

    def test_empty_server_configuration_fails_closed(self):
        self.assertFalse(is_valid_internal_api_key("anything", ""))
        self.assertFalse(is_valid_internal_api_key("anything", None))


if __name__ == "__main__":
    unittest.main()
