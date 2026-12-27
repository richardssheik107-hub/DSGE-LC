"""Signed steel production and smelter stock levels for the #608 calendar."""

from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal
from math import isfinite
from pathlib import Path

from . import dispatch_spring_calendar as signed
from .record import months, read, require


SOURCE = Path(__file__).resolve()
FILES = [signed.PLAN, signed.STOCK, signed.BOOK, Path(signed.__file__).resolve(), SOURCE]
STOCK_HALF = Decimal("0.5")
LevelRow = tuple[float, float, float, float, float, float, float, float]


def _previous(month):
    return (date.fromisoformat(month + "-01") - timedelta(days=1)).isoformat()[:7]


def _measure(value, half):
    level, width = Decimal(value), Decimal(half)
    require(level.is_finite() and width.is_finite() and level > width > 0,
            "Finite positive displayed level and half-step in physical tonnes")
    return level, width


def _factory_stock(row):
    require(row["stock_url"] and row["stock_sha256"], "Missing signed steel stock source")
    return _measure(row["mysteel"], STOCK_HALF)


def _assemble(plans, stocks, days):
    result = {}
    for day in days:
        previous = _previous(day)
        opening, closing = plans[previous], plans[day]
        prior = _measure(closing["prior"], closing["prior_half"])
        current = _measure(closing["reported"], closing["actual_half"])
        require(prior == _measure(opening["reported"], opening["actual_half"])
                and closing["plan_source"] == opening["report_source"]
                and closing["forecast"] == opening["release"],
                "Adjacent rows must share the same printed production issue and precision")
        opening_stock = _factory_stock(stocks[previous])
        closing_stock = _factory_stock(stocks[day])
        if previous in result:
            require(result[previous][2:4] == prior and result[previous][6:8] == opening_stock,
                    "Adjacent targets must reuse both physical endpoints")
        result[day] = (*prior, *current, *opening_stock, *closing_stock)
    return result


def levels(study: Path, edition: str, days: Iterable[str]) -> dict[str, LevelRow]:
    """Return prior Q, current Q, prior I and current I, each paired with its half-step."""
    calendar = read(signed.BOOK)
    expected = tuple(month for month in months(*calendar["months"]) if month != calendar["exclude"])
    require(len(expected) == 22 and tuple(days) == expected, "Use the original 22 ordered market targets")
    plans, stocks = signed.sources(Path(study), edition)
    exact = _assemble(plans, stocks, expected)
    result = {month: tuple(map(float, row)) for month, row in exact.items()}
    require(all(isfinite(value) for row in result.values() for value in row), "Finite float representation")
    return result
