"""Reproducible statistics for frozen score catalogs."""
from math import sqrt
from statistics import variance


def sample_sd(values):
    """Use the original release's binary64 variance and then take its square root.

    Python 3.11+ statistics.stdev can round one ULP differently because the
    square root precedes conversion to float. This preserves the archived SDs.
    """
    return sqrt(variance(values))
