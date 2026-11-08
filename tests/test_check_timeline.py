from pathlib import Path

from eval.check_timeline import check_record, check_timeline, load_records

FIX = Path(__file__).resolve().parents[1] / "data" / "fixtures"


def test_good_fixture_has_no_problems():
    res = check_timeline(load_records(FIX / "timeline_good.jsonl"))
    assert res["n_records"] == 4
    assert res["problems"] == {}
    assert res["skipped"] == {}


def test_bad_fixture_flags_every_record_for_the_right_reason():
    res = check_timeline(load_records(FIX / "timeline_bad.jsonl"))
    expected = {
        "bad-epoch-before-stimulus": "epoch starts before stimulus onset",
        "bad-rating-inside-epoch": "rating happens before the EEG epoch ends",
        "bad-decision-before-epoch-end": "decision made before the EEG epoch ends",
        "bad-revision-before-decision": "revision happens before the decision",
        "bad-revision-without-review": "not 'review'",
        "bad-mixed-clocks": "mixes _ms",
    }
    assert res["n_with_problems"] == len(expected) == res["n_records"]
    for rid, msg in expected.items():
        assert any(msg in p for p in res["problems"][rid]), (rid, res["problems"][rid])
    # the decision-before-epoch-end record has a valid revision order: only one problem
    assert len(res["problems"]["bad-decision-before-epoch-end"]) == 1


def test_missing_times_are_reported_as_skipped_not_passed():
    probs, skipped = check_record({"event_id": "x", "stimulus_onset_ms": 0, "policy_action": "review",
                                   "revision_text": "y"})
    assert probs == []
    assert "decision_time -> revision_time" in skipped


def test_default_epoch_window_from_cli():
    r = {"event_id": "x", "stimulus_onset_ms": 0, "rating_time_ms": 300}
    assert check_record(r)[0] == []                               # no epoch info -> nothing to compare
    assert check_record(r, default_epoch_ms=(0, 600))[0]           # 0-600 ms epoch -> rating inside it


P3_STYLE = {"event_id": "x", "stimulus_onset_utc": "2026-11-08T01:05:50.644+00:00",
            "rating_time_utc": "2026-11-08T01:05:51.319+00:00"}


def test_response_inside_epoch_flagged():
    # P3's runner: first answer 172 ms after onset, final rating after the epoch
    probs, _ = check_record({**P3_STYLE, "noticed_response_elapsed_ms": 172}, default_epoch_ms=(0, 600))
    assert len(probs) == 1
    assert "noticed_response_elapsed_ms falls inside the EEG epoch" in probs[0] and "172 ms" in probs[0]


def test_response_outside_epoch_passes():
    assert check_record({**P3_STYLE, "noticed_response_elapsed_ms": 650}, default_epoch_ms=(0, 600)) == ([], [])
    # exactly at the epoch end counts as outside, like the rating rule
    assert check_record({**P3_STYLE, "noticed_response_elapsed_ms": 600}, default_epoch_ms=(0, 600))[0] == []


def test_absolute_response_and_time_fields_on_monotonic_clock():
    r = {"event_id": "x", "stimulus_onset_ms": 1000, "epoch_start_ms": 1000, "epoch_end_ms": 1600,
         "button_response_ms": 1300, "judged_wrong_time_ms": 1800}
    probs, _ = check_record(r)
    assert len(probs) == 1 and "button_response_ms" in probs[0] and "300 ms after onset" in probs[0]


def test_response_before_onset_flagged():
    probs, _ = check_record({**P3_STYLE, "noticed_response_elapsed_ms": -20}, default_epoch_ms=(0, 600))
    assert any("before stimulus onset" in p for p in probs)


def test_response_without_epoch_or_on_wrong_clock_is_skipped_not_passed():
    probs, skipped = check_record({**P3_STYLE, "noticed_response_elapsed_ms": 172})   # no epoch window
    assert probs == [] and "noticed_response_elapsed_ms vs EEG epoch" in skipped
    probs, skipped = check_record({**P3_STYLE, "button_response_ms": 1300}, default_epoch_ms=(0, 600))
    assert probs == [] and "button_response_ms vs EEG epoch" in skipped          # absolute ms vs UTC onset


def test_equal_times_allowed():
    r = {"event_id": "x", "stimulus_onset_ms": 0, "epoch_start_ms": 0, "epoch_end_ms": 600,
         "rating_time_ms": 600, "decision_time_ms": 600, "revision_time_ms": 600, "policy_action": "review"}
    assert check_record(r)[0] == []
