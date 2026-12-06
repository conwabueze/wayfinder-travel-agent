"""Search fictional hotel data for the Wayfinder demonstration."""

from langchain_core.tools import tool
from pydantic import BaseModel, Field


class HotelSearchInput(BaseModel):
    city: str = Field(
        description="Destination city, for example Tokyo."
    )
    max_nightly_price: float | None = Field(
        default=None,
        ge=0,
        description="Maximum illustrative nightly base rate in USD."
    )
    include_maximum: bool = Field(
        default=True,
        description="False for a strict limit such as 'under $200'; true for 'at most $200'.",
    )
    currency: str = Field(
        default="USD",
        description="Currency code; sample inventory supports USD only."
    )
    breakfast_required: bool = Field(
        default=False,
        description="Whether breakfast must be included."
    )


HOTELS = [
    {
        "name": "Sakura Garden Hotel",
        "city": "Tokyo",
        "nightly_rate": 150,
        "currency": "USD",
        "breakfast_included": True,
    },
    {"name": "Kumo City House", "city": "Tokyo", "nightly_rate": 200, "currency": "USD", "breakfast_included": True},
    {"name": "Hikari Stay", "city": "Tokyo", "nightly_rate": 120, "currency": "USD", "breakfast_included": False},
    {"name": "Maple River Inn", "city": "Kyoto", "nightly_rate": 175, "currency": "USD", "breakfast_included": True},
    {"name": "Central Grove Hotel", "city": "New York", "nightly_rate": 220, "currency": "USD", "breakfast_included": True},
]

DATA_NOTE = (
    "Fictional sample hotels and illustrative rates per room per night before taxes "
    "and fees; not live prices or bookable offers. Availability is not checked."
)


@tool(args_schema=HotelSearchInput)
def search_hotels(
    city: str,
    max_nightly_price: float | None = None,
    include_maximum: bool = True,
    currency: str = "USD",
    breakfast_required: bool = False,
) -> dict:
    """Search fictional hotel inventory by city, nightly USD base-rate budget, and included breakfast.

    Use for hotel recommendations. Only USD sample prices are supported; do not use
    for availability, bookings, other amenities, or live hotel offers.
    """
    if currency.strip().upper() != "USD":
        return {"status": "unsupported_currency", "hotels": [], "data_note": DATA_NOTE}

    matches = []
    for hotel in HOTELS:
        if hotel["city"].casefold() != city.strip().casefold():
            continue
        if breakfast_required and not hotel["breakfast_included"]:
            continue
        if max_nightly_price is not None:
            rate = hotel["nightly_rate"]
            if rate > max_nightly_price or (rate == max_nightly_price and not include_maximum):
                continue
        matches.append(hotel)

    return {
        "status": "matches_found" if matches else "no_matches",
        "hotels": matches,
        "data_note": DATA_NOTE,
    }
