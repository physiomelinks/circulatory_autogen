"""How many steps of ``dt`` a run takes, counted the same way by every solver and reader."""
import math


def step_count(duration, dt):
    """The whole steps of ``dt`` in ``duration``: ``int(duration / dt)``, without losing one to
    rounding (0.29 / 0.01 is 28.999999999999996, and 29 steps).

    A step counts as whole when less than 1e-9 of it is missing, or the rounding error of the
    division if that is larger (more than about a million steps). A ``duration`` that ``dt`` does not
    divide is still rounded down: 1 s at 0.0073 is 136 steps.
    """
    steps = duration / dt
    return int(steps + 1e-9 + 4 * math.ulp(steps))
