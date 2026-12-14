"""arbiter_kb/memmod/motion.py, nth_pass: the time of the n-th pass of a to-and-fro object over a place (rule T1 of
ai/plans/pi05_exec.md, "原则三的细则"). Synthetic motions only; every expectation is derived from the rule, not from
the code. The tests of motion.event and of the wait step are in tests/test_memmod.py."""
import numpy as np
import pytest

A, B = np.array([0.10, -0.15]), np.array([0.10, 0.15])  # the two ends of the path (0.30 m)
NOISE_M = 0.002


def path(times, leg, a=A, b=B, ease=True):
    """Positions at `times` of an object that leaves `a` at time 0, reaches `b` after `leg` steps and returns, and so
    on. ease: slow at the ends and fast in the middle (not an even speed), else an even speed."""
    times = np.asarray(times, float)
    k, ph = np.floor(times / leg), (times % leg) / leg
    s = (1 - np.cos(np.pi * ph)) / 2 if ease else ph
    s = np.where(k % 2 == 1, 1 - s, s)
    return a + np.outer(s, b - a)


def true_pass(n, leg, f, ease=True):
    """The exact time of the n-th pass (n counted from time 0) over the point at the fraction f of the way a -> b."""
    ph = np.arccos(1 - 2 * f) / np.pi if ease else f
    return (n - 1 + (ph if n % 2 == 1 else 1 - ph)) * leg


def seen(t_end, leg, seed=0, t0=0, noise=NOISE_M, **kw):
    t = np.arange(t0, t_end + 1)
    xy = path(t, leg, **kw)
    return t, xy + np.random.default_rng(seed).normal(0, noise, xy.shape)


def place_at(f, a=A, b=B, off=0.0):
    d = (b - a) / np.linalg.norm(b - a)
    return a + f * (b - a) + off * np.array([-d[1], d[0]])


# the first turn has been seen for this long when the prediction is asked: the plan's measured "legs of 60/80 steps
# predicted by step 80-96, legs of 120 by step 144"
AFTER_TURN = {60: 20, 80: 16, 120: 24}


@pytest.mark.parametrize("leg", [60, 80, 120])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_passes_not_yet_seen_are_predicted_right_after_the_first_turn(leg, seed):
    """T1: one turn and one pass seen, the place at two thirds of the path (not the middle), an uneven speed and 2 mm
    of noise: passes 2 to 5 are predicted within 3 steps, and the pass already seen is counted directly."""
    from arbiter_kb.memmod import motion

    t, xy = seen(leg + AFTER_TURN[leg], leg, seed)
    place = place_at(2 / 3)
    for n in (2, 3, 4, 5):
        when, facts = motion.nth_pass(t, xy, place, n)
        assert isinstance(facts, dict)
        assert when is not None and abs(when - true_pass(n, leg, 2 / 3)) <= 3, (n, when, true_pass(n, leg, 2 / 3))
    when, _ = motion.nth_pass(t, xy, place, 1)
    assert when is not None and abs(when - true_pass(1, leg, 2 / 3)) <= 3


@pytest.mark.parametrize("leg", [60, 80, 120])
def test_the_place_may_be_on_either_side_of_the_middle_and_the_path_need_not_follow_an_axis(leg):
    """T1: nothing assumes the place in the middle or the path along an axis: a slanted path, the place at one third
    and 1 cm beside the line (the pass is where the object is nearest to it)."""
    from arbiter_kb.memmod import motion

    a, b = np.array([-0.05, -0.12]), np.array([0.13, 0.12])
    t, xy = seen(leg + AFTER_TURN[leg], leg, 3, a=a, b=b)
    place = place_at(1 / 3, a, b, off=0.01)
    for n in (1, 2, 3, 4, 5):
        when, _ = motion.nth_pass(t, xy, place, n)
        assert when is not None and abs(when - true_pass(n, leg, 1 / 3)) <= 3, (n, when)


@pytest.mark.parametrize("leg", [60, 80])
def test_an_even_speed_also_works(leg):
    from arbiter_kb.memmod import motion

    t, xy = seen(leg + AFTER_TURN[leg], leg, 4, ease=False)
    for n in (1, 2, 3, 4, 5):
        when, _ = motion.nth_pass(t, xy, place_at(2 / 3), n)
        assert when is not None and abs(when - true_pass(n, leg, 2 / 3, ease=False)) <= 3, (n, when)


def test_the_prediction_stays_within_the_tolerance_as_more_is_seen():
    """T1: after the first turn the prediction of the third pass stays within 3 steps of the truth at every later
    moment it is asked, up to the pass itself."""
    from arbiter_kb.memmod import motion

    leg, truth = 60, true_pass(3, 60, 2 / 3)
    for end in range(leg + AFTER_TURN[leg], int(truth), 8):
        t, xy = seen(end, leg, 5)
        when, _ = motion.nth_pass(t, xy, place_at(2 / 3), 3)
        assert when is not None and abs(when - truth) <= 3, (end, when)


def test_passes_already_seen_are_counted_directly():
    """T1: with five legs seen, passes 1 to 5 are the ones seen (within 3 steps)."""
    from arbiter_kb.memmod import motion

    for leg in (60, 120):
        t, xy = seen(5 * leg, leg, 6)
        for n in (1, 2, 3, 4, 5):
            when, _ = motion.nth_pass(t, xy, place_at(2 / 3), n)
            assert when is not None and abs(when - true_pass(n, leg, 2 / 3)) <= 3, (leg, n, when)


def test_without_a_place_there_is_no_time_and_the_middle_is_not_used():
    """T1: place None gives None for every n, however much has been seen (the middle of the two ends is not a
    stand-in), and the answer is still a pair with a dict of facts."""
    from arbiter_kb.memmod import motion

    t, xy = seen(300, 60, 7)
    for n in (1, 2, 3):
        out = motion.nth_pass(t, xy, None, n)
        assert isinstance(out, tuple) and len(out) == 2 and out[0] is None and isinstance(out[1], dict)


def test_too_little_motion_gives_no_time():
    """T1: a range under 0.08 m is not a moving object: None, even though it goes to and fro over the place."""
    from arbiter_kb.memmod import motion

    a, b = np.array([0.10, -0.03]), np.array([0.10, 0.03])  # 0.06 m
    t, xy = seen(300, 60, 8, a=a, b=b, noise=0.0005)
    for n in (1, 2, 3):
        assert motion.nth_pass(t, xy, place_at(2 / 3, a, b), n)[0] is None
    still = np.tile(A, (200, 1)) + np.random.default_rng(9).normal(0, NOISE_M, (200, 2))
    assert motion.nth_pass(np.arange(200), still, A, 1)[0] is None


def test_a_pass_seen_before_any_turn_is_counted():
    """T1: "seen passes are counted directly": the first pass (36.5) is known at step 45, before the turn at 60."""
    from arbiter_kb.memmod import motion

    t, xy = seen(45, 60, 10)
    when, _ = motion.nth_pass(t, xy, place_at(2 / 3), 1)
    assert when is not None and abs(when - true_pass(1, 60, 2 / 3)) <= 3


def test_a_prediction_needs_one_turn_and_one_pass_seen():
    """T1: before the first turn a pass not yet seen is not known. A turn without any pass seen (the record starts
    after the place) is not enough either."""
    from arbiter_kb.memmod import motion

    t, xy = seen(45, 60, 10)  # the pass at 36.5 seen, the turn at 60 not yet
    for n in (2, 3):
        assert motion.nth_pass(t, xy, place_at(2 / 3), n)[0] is None
    t, xy = seen(30, 60, 11)  # neither a pass nor a turn
    assert motion.nth_pass(t, xy, place_at(2 / 3), 1)[0] is None
    t, xy = seen(80, 60, 12, t0=30)  # from mid-leg, past the place at one third (23.5): the turn at 60, no pass yet
    for n in (1, 2):
        assert motion.nth_pass(t, xy, place_at(1 / 3), n)[0] is None


def test_a_record_that_starts_in_the_middle_of_a_leg():
    """T1: "seen passes are counted directly; the first leg is a whole leg only if the object starts from rest". The
    record starts at step 30 of a leg, past the place: the first pass seen is on the way back (96.5). With two turns
    seen (60, 120) the leg is measured between them and the later passes follow, one per leg, the direction not yet
    seen mirrored."""
    from arbiter_kb.memmod import motion

    leg, place = 60, place_at(1 / 3)
    t, xy = seen(2 * leg + 20, leg, 13, t0=30)
    truth = {n: true_pass(n + 1, leg, 1 / 3) for n in (1, 2, 3, 4)}  # the n-th pass seen is the (n + 1)-th from time 0
    when, _ = motion.nth_pass(t, xy, place, 1)
    assert when is not None and abs(when - truth[1]) <= 3
    for n in (2, 3, 4):
        when, _ = motion.nth_pass(t, xy, place, n)
        assert when is not None and abs(when - truth[n]) <= 3, (n, when, truth[n])


# ---- found by the independent review of the timed mode (ai/plans/pi05_exec.md) -------------------------------------
def test_an_object_that_rests_before_it_starts_has_its_first_leg_counted_from_when_it_leaves():
    """T1: "a leg is the time between two turns; before the second turn, between the start and the first turn if the
    object started from rest". An object that rests for 25 steps and then goes (leg 120): the leg is not 145."""
    from arbiter_kb.memmod import motion

    leg, rest = 120, 25
    t = np.arange(0, rest + leg + 24 + 1)
    xy = path(np.maximum(t - rest, 0), leg) + np.random.default_rng(3).normal(0, NOISE_M, (len(t), 2))
    for n in (2, 3, 4):
        when, _ = motion.nth_pass(t, xy, place_at(2 / 3), n)
        # the start of a slow stretch is a rough measurement: within a tenth of a leg, not within 3 steps
        assert when is not None and abs(when - (rest + true_pass(n, leg, 2 / 3))) <= 0.1 * leg, (n, when)


def test_an_object_that_stands_still_shows_no_turns():
    """A turn is a turn of the path, not jitter: an object that went half a leg further after one turn and then
    stands still for 300 frames (2 mm of noise) has one turn, not more."""
    from arbiter_kb.memmod import motion

    leg = 80
    t = np.arange(0, 120 + 300 + 1)
    xy = path(np.minimum(t, 120), leg) + np.random.default_rng(5).normal(0, NOISE_M, (len(t), 2))
    origin, axis = motion.line(xy)
    marks, _ = motion.legs(t, (xy - origin) @ axis)
    assert len(marks) - 1 == 1, marks
