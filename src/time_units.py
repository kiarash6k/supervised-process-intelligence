"""Shared time-unit conversion for process durations."""

SECONDS_PER_UNIT = {
    "hours": 3600,
    "days": 86400,
}


def seconds_per_unit(time_unit: str) -> int:
    """
    Return the number of seconds in the selected time unit.

    Args:
        time_unit (str): The time unit, "hours" or "days".

    Returns:
        int: The number of seconds in one unit.

    Raises:
        ValueError: If the time unit is unsupported.
    """
    if not isinstance(time_unit, str) or time_unit not in SECONDS_PER_UNIT:
        raise ValueError("time_unit must be 'hours' or 'days'.")

    return SECONDS_PER_UNIT[time_unit]
