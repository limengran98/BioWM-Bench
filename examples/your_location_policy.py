"""Example for scripts/external_locations.py. Replace the ranking function."""


def select(view):
    """Return exactly view.k different location IDs, all from view.candidates."""
    def priority(c):
        # Both numbers come from the history available to this policy.
        return 0.5 * c.priority + 0.5 * c.disagreement

    ordered = sorted(view.candidates, key=lambda c: (-priority(c), c.unit))
    return [c.unit for c in ordered[:view.k]]
