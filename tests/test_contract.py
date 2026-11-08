from eval.schema import validate_decision, validate_event, validate_prediction

GOOD = {"event_id": "trial-0004-step-02", "source": "eeg_cnn", "prob_perceived_problem": 0.81,
        "confidence": 0.73, "quality_ok": True, "model_version": "eeg_cnn_v1",
        "epoch_start_ms_from_event": 0, "epoch_end_ms_from_event": 600,
        "inference_latency_ms": 25, "is_live": False}


def test_readme_example_is_valid():
    assert validate_prediction(GOOD) == []


def test_missing_field_caught():
    bad = dict(GOOD)
    del bad["is_live"]
    assert any("is_live" in e for e in validate_prediction(bad))


def test_probability_range_caught():
    assert validate_prediction({**GOOD, "prob_perceived_problem": 1.4})


def test_bool_not_accepted_as_number():
    assert validate_prediction({**GOOD, "confidence": True})


def test_epoch_window_order():
    assert validate_prediction({**GOOD, "epoch_end_ms_from_event": 0})


def test_event_requires_ids_and_no_secrets():
    e = {"event_id": "a", "participant_id": "p01", "session_id": "s01", "trial_id": "t1",
         "step_index": 1, "source": "live_pilot"}
    assert validate_event(e) == []
    assert validate_event({**e, "api_key": "x"})


def test_decision_actions():
    d = {"step_id": "a", "prompt_id": "b", "step_text": "...", "predictor_source": "mock",
         "trigger_probability": 0.9, "policy_threshold": 0.8, "policy_action": "review"}
    assert validate_decision(d) == []
    assert validate_decision({**d, "policy_action": "explode"})


DECISION = {"step_id": "a", "prompt_id": "b", "step_text": "...", "predictor_source": "mock",
            "trigger_probability": 0.9, "policy_threshold": 0.8, "policy_action": "review"}


def test_decision_probability_and_threshold_must_be_numbers_in_unit_range():
    for k in ("trigger_probability", "policy_threshold"):
        for bad in (None, "0.9", True, 1.2, -0.1, float("nan")):
            errs = validate_decision({**DECISION, k: bad})
            assert any(k in e for e in errs), (k, bad, errs)
        for ok in (0, 0.0, 1, 1.0, 0.5):
            assert validate_decision({**DECISION, k: ok}) == [], (k, ok)


def test_abstain_with_null_probability_passes():
    assert validate_decision({**DECISION, "policy_action": "abstain", "trigger_probability": None}) == []


def test_review_with_null_probability_fails():
    errs = validate_decision({**DECISION, "policy_action": "review", "trigger_probability": None})
    assert any("trigger_probability" in e and "abstain" in e for e in errs)


def test_continue_with_null_probability_fails():
    errs = validate_decision({**DECISION, "policy_action": "continue", "trigger_probability": None})
    assert any("trigger_probability" in e for e in errs)


def test_threshold_never_null_even_when_abstaining():
    errs = validate_decision({**DECISION, "policy_action": "abstain", "trigger_probability": None,
                              "policy_threshold": None})
    assert len(errs) == 1 and "policy_threshold" in errs[0]


def test_abstain_still_rejects_bad_numbers():
    assert validate_decision({**DECISION, "policy_action": "abstain", "trigger_probability": 1.5})
