import pytest

from vamm.utils.commons import format_time, format_with_prefix, timer


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (12.0, "s", "12.0s"),
        (1200.0, "B", "1.2KB"),
        (0.001, "s", "1.0ms"),
    ],
)
def test_format_with_prefix(value, unit, expected):
    assert format_with_prefix(value, unit=unit) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.25, "250.0ms"),
        (65, " 1m  5s"),
        (3601, " 1h  0m"),
        (86400, " 1d  0h"),
    ],
)
def test_format_time(seconds, expected):
    assert format_time(seconds) == expected


def test_timer_prints_elapsed_time(capsys):
    with timer("elapsed", decimal_digits=3):
        pass

    output = capsys.readouterr().out
    assert output.startswith("elapsed ")


def test_timer_prints_elapsed_time_when_context_raises(capsys):
    with pytest.raises(RuntimeError, match="failure"):
        with timer("elapsed"):
            raise RuntimeError("failure")

    assert capsys.readouterr().out.startswith("elapsed ")
