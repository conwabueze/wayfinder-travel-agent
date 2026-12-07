"""Checks for the hotel tool's traveler-facing filtering rules."""

import unittest

from pydantic import ValidationError

from tools.hotel import search_hotels


class HotelSearchTests(unittest.TestCase):
    def test_under_budget_excludes_exact_boundary(self):
        result = search_hotels.invoke({
            "city": "Tokyo", "max_nightly_price": 200,
            "include_maximum": False, "breakfast_required": True,
        })
        self.assertEqual([hotel["nightly_rate"] for hotel in result["hotels"]], [150])

    def test_at_most_budget_includes_exact_boundary(self):
        result = search_hotels.invoke({
            "city": "Tokyo", "max_nightly_price": 200,
            "include_maximum": True, "breakfast_required": True,
        })
        self.assertEqual([hotel["nightly_rate"] for hotel in result["hotels"]], [150, 200])

    def test_breakfast_required_filters_out_hotels_without_it(self):
        result = search_hotels.invoke({"city": "Tokyo", "breakfast_required": True})
        self.assertTrue(result["hotels"])
        self.assertTrue(all(hotel["breakfast_included"] for hotel in result["hotels"]))
        self.assertNotIn("Hikari Stay", [hotel["name"] for hotel in result["hotels"]])

    def test_unspecified_breakfast_does_not_filter_out_hotels(self):
        result = search_hotels.invoke({"city": "Tokyo"})
        self.assertIn("Hikari Stay", [hotel["name"] for hotel in result["hotels"]])

    def test_city_comparison_ignores_case_and_whitespace(self):
        result = search_hotels.invoke({"city": "  tOkYo  "})
        self.assertEqual(result["status"], "matches_found")
        self.assertEqual(len(result["hotels"]), 3)
        self.assertTrue(all(hotel["city"] == "Tokyo" for hotel in result["hotels"]))

    def test_no_match_does_not_return_unfiltered_hotels(self):
        result = search_hotels.invoke({"city": "Tokyo", "max_nightly_price": 50})
        self.assertEqual(result["status"], "no_matches")
        self.assertEqual(result["hotels"], [])

    def test_unsupported_currency_is_reported(self):
        result = search_hotels.invoke({"city": "Tokyo", "currency": "EUR"})
        self.assertEqual(result["status"], "unsupported_currency")
        self.assertEqual(result["hotels"], [])

    def test_negative_budget_is_rejected(self):
        with self.assertRaises(ValidationError):
            search_hotels.invoke({"city": "Tokyo", "max_nightly_price": -1})

    def test_result_includes_price_and_availability_limitations(self):
        result = search_hotels.invoke({"city": "Tokyo"})
        self.assertIn("before taxes", result["data_note"])
        self.assertIn("Availability is not checked", result["data_note"])


if __name__ == "__main__":
    unittest.main()
