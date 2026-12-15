"""Validate the paired Daily cohort and write aggregate eligibility counts."""

import numpy as np
from daily_data import audit, destination, execute, require, save_json


def select_calibration(first_session, all_readings, unresolved_times, windows):
    """Select timed readings before testing waveform availability.

    Each reading is a tuple (start_s, end_s, SBP, DBP). The windows mapping is
    indexed by reading, then by a sortable pseudonymous device key, then by
    start time in milliseconds. Each value indexes a validated input window.
    """
    first = sorted(set(first_session))[:3]
    require(len(first) == 3, "The first formal session must have three timed readings")
    ledger = set(all_readings)
    require(set(first) <= ledger, "Session and ledger disagree")
    selected = first + sorted(r for r in ledger if r[0] > first[-1][1])[:2]
    require(
        len(selected) == 5 and all(r[0] < r[1] for r in selected), "Five timed readings required"
    )
    require(all(sum(r[0] == s[0] for s in ledger) == 1 for r in selected), "Conflicting reading")
    require(all(a[1] <= b[0] for a, b in zip(selected, selected[1:])), "Overlapping readings")
    require(not any(t <= selected[-1][0] for t in unresolved_times), "Unresolved chronology")
    require(all(windows.get(r) for r in selected), "An early reading has no paired PPG")
    preferred = min(windows[selected[0]])
    groups = []
    for r in selected:
        available = windows[r]
        device = preferred if preferred in available else min(available)
        rows = available[device]
        require(len(rows) > 0, "Missing selected device windows")
        groups.append((r, [rows[t] for t in sorted(rows)[:5]]))
    return groups


def match_window(event, intervals, timestamps_ms, samples, raw_window, window_index, label):
    """Check a stored green-channel segment against one trace and timed cuff ledger.

    Inputs are for a single user, device and session. Intervals are in acquisition
    order, expressed as (start_s, end_s, SBP, DBP). Boundaries are half open.
    The sensor trace has already been deduplicated and sorted by the custodian.
    """
    times = np.asarray(timestamps_ms)
    trace = np.asarray(samples)
    require(times.ndim == 1 and times.shape == trace.shape, "Unexpected trace shape")
    parts = []
    owners = []
    for j, (start, stop, _, _) in enumerate(intervals):
        if start <= 0 or start >= stop:
            continue
        part = np.flatnonzero((times >= 1000 * start) & (times < 1000 * stop))
        if len(part):
            parts.append(part)
            owners.append(np.full(len(part), j))
    if not parts:
        return False
    index = np.concatenate(parts)
    owner = np.concatenate(owners)
    i = int(window_index) * 200
    j = i + 1000
    if i < 0 or j > len(index) or owner[i] != owner[j - 1] or intervals[owner[i]] != event:
        return False
    selected = index[i:j]
    if not np.array_equal(raw_window, trace[selected]) or tuple(label) != tuple(event[2:]):
        return False
    start, stop, _, _ = event
    if any(start < other[1] and stop > other[0] and other != event for other in intervals):
        return False
    t = times[selected].astype(np.int64)
    dt = np.diff(t)
    return bool(
        t[0] >= start * 1000
        and t[-1] < stop * 1000
        and dt.min() > 0
        and dt.max() <= 100
        and 9500 <= t[-1] - t[0] <= 10500
    )


def prepare(study, output):
    output = destination(output, study)
    _, _, counts = audit(study)
    save_json(output, counts)
    return counts


if __name__ == "__main__":
    execute(prepare, __doc__)
