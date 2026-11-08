"""Streamlit-independent workflow. Only explicit transitions append audit events."""
import json
import time
from pathlib import Path
from uuid import uuid4

from agent import get_steps, review
from eeg import utc_now, validate_prediction
from policy import decide


class Workflow:
    def __init__(self, task="Python function", mode="EEG-assisted", interval=8,
                 cooldown=10, max_reviews=1, log_dir=None, clock=time.monotonic,
                 threshold=0.80, min_confidence=0.60):
        self.run_id = str(uuid4())
        self.task, self.mode = task, mode
        self.interval, self.cooldown, self.max_reviews = interval, cooldown, max_reviews
        self.clock = clock
        self.threshold, self.min_confidence = threshold, min_confidence
        self.decisions = []
        self.decision = None
        self.decision_finalized = False
        self.log_path = Path(log_dir) / f"{self.run_id}.jsonl" if log_dir else None
        self.steps = [dict(s, step_id=f"{self.run_id}:{i+1}", original=s["text"]) for i, s in enumerate(get_steps(task))]
        self.index = 0
        self.state = "running"
        self.completed = []
        self.conversation = []
        self.task_context = []
        self.pending_steering = None
        self.steering = []
        self.events = []
        self.seen = set()
        self.reviews = 0
        self.last_review = None
        self.proposal = None
        self.pending_comment = None
        self.eeg_event = None
        self.pending_prediction = None
        self.input_status = "Waiting for EEG input."
        self.input_attempted = False
        self.allowed = mode != "EEG-assisted"
        self.presented = False
        self.ready_at = None
        self.log_error = None
        self.log("run_started", task=task, mode=mode)

    @property
    def current(self):
        return self.steps[self.index] if self.index < len(self.steps) else None

    def log(self, action, **data):
        record = {"run_id": self.run_id, "step_id": self.current["step_id"] if self.current else None,
                  "action": action, "utc": utc_now(), "monotonic": self.clock(), **data}
        self.events.append(record)
        self.append_jsonl(self.log_path, record)

    def append_jsonl(self, path, record):
        if path:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError as exc:
                self.log_error = f"Audit file unavailable ({type(exc).__name__}); in-memory log remains downloadable."

    def present(self):
        if self.presented or self.state != "running":
            return
        self.presented = True
        self.presented_mono = self.clock()
        self.presented_at = utc_now()
        self.ready_at = self.clock() + self.interval
        self.log("step_presented", original_text=self.current["original"], text=self.current["text"])
        if self.mode != "EEG-assisted":
            self.input_status = "No feedback — continue." if self.mode == "No feedback" else "Continue or request manual review."
        if self.mode == "No feedback":
            self.make_decision("continue", "no_feedback")

    def receive(self, event, source_mode):
        if not self.presented or self.state != "running" or self.allowed or self.pending_prediction:
            return False
        if isinstance(event, dict) and event.get("event_id") in self.seen:
            return False
        self.input_attempted = True
        try:
            event = validate_prediction(event)
            if event.get("step_id") != self.current["step_id"]:
                raise ValueError("Stale or mismatched prediction step_id.")
            if event["is_live"] != (source_mode == "live"):
                raise ValueError("Invalid live provenance.")
            if source_mode in ("mock", "offline_replay") and event["source"] != source_mode:
                raise ValueError("Prediction source does not match the selected adapter.")
        except ValueError as exc:
            self.input_status = str(exc)
            self.log("prediction_rejected", reason=self.input_status)
            return False
        self.seen.add(event["event_id"])
        self.eeg_event = dict(event)
        self.log("prediction_received", prediction=self.eeg_event)
        if source_mode == "offline_replay":
            self.pending_prediction = event
            self.input_status = "Replaying the recorded epoch window (simulated timing)."
            self.process_pending_prediction()
        else:
            self.apply_prediction(event)
        return True

    def process_pending_prediction(self):
        if self.state != "running" or self.pending_prediction is None:
            return False
        event = self.pending_prediction
        elapsed_ms = (self.clock() - self.presented_mono) * 1000
        if elapsed_ms < event["epoch_end_ms_from_event"]:
            return False
        self.pending_prediction = None
        self.apply_prediction(event)
        return True

    def apply_prediction(self, event):
        action = decide(event["prob_perceived_problem"], event["confidence"],
                        event["quality_ok"], self.threshold, self.min_confidence)
        self.make_decision(action, event["source"], event["prob_perceived_problem"])
        if action == "review":
            self.input_status = "Possible issue flagged — review this step?"
            self.pause("possible_issue")
        elif action == "abstain":
            self.input_status = "Signal unclear — continuing without review."
            self.allowed = True
        else:
            self.input_status = "Continue — no review requested by the policy."
            self.allowed = True

    def make_decision(self, action, source, probability=None):
        self.decision = {
            "step_id": self.current["step_id"], "prompt_id": self.task,
            "step_text": self.current["text"], "predictor_source": source,
            "trigger_probability": probability, "policy_threshold": self.threshold,
            "policy_action": action, "revision_text": None,
            "human_accepted_revision": None,
            "decision_time_ms": (self.clock() - self.presented_mono) * 1000,
            "revision_time_ms": None,
            "stimulus_onset_ms": 0,
        }
        if self.eeg_event and source not in ("unavailable", "manual_feedback", "no_feedback"):
            if self.eeg_event["source"] == "offline_replay":
                for key in ("epoch_start_ms_from_event", "epoch_end_ms_from_event"):
                    self.decision[key] = self.eeg_event[key]
            self.decision["event_id"] = self.eeg_event["event_id"]
        self.log("policy_decision", **self.decision)

    def finalize_decision(self):
        if not self.presented or self.decision_finalized:
            return
        if self.decision is None:
            source = {"Manual feedback": "manual_feedback", "No feedback": "no_feedback"}.get(self.mode, "unavailable")
            self.make_decision("continue" if self.allowed and source != "unavailable" else "abstain", source)
        record = dict(self.decision)
        self.decisions.append(record)
        path = self.log_path.parent / "decisions.jsonl" if self.log_path else None
        self.append_jsonl(path, record)
        self.decision_finalized = True

    def pause(self, reason="manual_feedback"):
        if self.state != "running" or not self.presented:
            return
        if reason == "manual_feedback" and self.decision is None:
            self.make_decision("review", "manual_feedback")
        self.state = "paused_for_feedback"
        self.log("pause", reason=reason, original_text=self.current["text"])

    def review_block(self):
        if self.reviews >= self.max_reviews:
            return "The request limit has been reached. Continue without changes, or restart."
        if self.last_review is not None and self.clock() - self.last_review < self.cooldown:
            return "The review cooldown is active. Continue without changes, or try again at a later checkpoint."
        return None

    def say(self, role, text):
        self.conversation.append({"role": role, "text": text, "step_id": self.current["step_id"]})

    def feedback(self, choice, comment=None):
        if self.state not in ("paused_for_feedback", "awaiting_clarification"):
            return
        if choice not in ("Yes", "No", "Submit"):
            return
        if choice in ("Yes", "No") and self.state != "paused_for_feedback":
            return
        if choice == "Submit" and not (comment and comment.strip()):
            return
        self.log("user_feedback", response=choice, comment=comment, original_text=self.current["text"])
        self.say("user", comment if choice == "Submit" else choice)
        if choice == "No":
            self.resume()
            self.advance()  # Deliberately bypass the reading timer, exactly once.
        elif choice == "Yes":
            self.state = "awaiting_clarification"
            self.say("assistant", "What do you need help with?")
            self.log("clarification_requested")
        else:
            self.task_context.append(comment)  # Retain the exact submitted text.
            self.log("clarification_submitted", comment=comment)
            blocked = self.review_block()
            if blocked:
                self.input_status = blocked
                self.log("review_blocked", reason=blocked)
                self.say("assistant", "I can’t process another request right now: " + blocked)
                self.state = "awaiting_answer_continue"
                return
            self.reviews += 1
            self.last_review = self.clock()
            self.pending_comment = comment
            self.state = "responding"
            self.log("review_requested", request_number=self.reviews, comment=comment)

    def perform_review(self, reviewer=review):
        if self.state != "responding":
            return
        review_started = self.clock()
        result = reviewer(self.task, self.index, self.current["text"], self.pending_comment)
        self.proposal = result.get("revision")
        if self.proposal:
            self.decision["human_accepted_revision"] = None
            self.decision["revision_text"] = self.proposal
            self.decision["revision_time_ms"] = (self.clock() - self.presented_mono) * 1000
        self.say("assistant", result["response"])
        self.pending_steering = result if result.get("steering") else None
        if result.get("supported") is False:
            self.log("unsupported_request", comment=self.pending_comment)
        self.log("review_response", model_source="scripted", response=result["response"],
                 revision_time_ms=self.decision["revision_time_ms"],
                 agent_call_time_ms=(self.clock() - review_started) * 1000,
                 original_text=self.current["text"], comment=self.pending_comment, proposed_revision=self.proposal)
        if self.proposal:
            self.state = "awaiting_revision_decision"
        else:
            self.apply_steering()
            self.state = "awaiting_answer_continue"

    def apply_steering(self):
        if not self.pending_steering:
            return
        result = self.pending_steering
        updates = result.get("future_steps", {})
        for index, text in updates.items():
            if self.index < index < len(self.steps):
                self.steps[index]["text"] = text
        instruction = {"comment": self.pending_comment, "kind": result["steering"]}
        self.steering.append(instruction)
        self.log("steering_applied", **instruction, future_steps=updates)
        self.pending_steering = None

    def continue_after_answer(self):
        if self.state != "awaiting_answer_continue":
            return
        self.log("answer_acknowledged")
        self.resume()
        self.advance()

    def decide(self, accept):
        if self.state != "awaiting_revision_decision":
            return
        self.log("revision_decision", decision="accept" if accept else "keep_original",
                 original_text=self.current["text"], proposed_revision=self.proposal)
        self.decision["human_accepted_revision"] = accept
        if accept:
            self.current["text"] = self.proposal
            self.apply_steering()
        elif self.pending_steering:
            self.log("steering_declined", comment=self.pending_comment)
            self.pending_steering = None
        self.proposal = None
        self.resume()

    def resume(self):
        self.state = "running"
        self.allowed = True
        self.input_status = "Checkpoint resolved — continue when ready."
        self.ready_at = self.clock() + self.interval
        self.log("resume")

    def manual_fallback(self):
        if self.state == "running" and self.presented and not self.allowed:
            self.pending_prediction = None
            self.log("manual_fallback", reason=self.input_status)
            self.make_decision("abstain", "unavailable")
            self.input_status = "Explicit manual fallback; no predictor score inferred."
            self.resume()

    def advance(self, automatic=False):
        if self.state != "running" or not self.presented or not self.allowed:
            return False
        if automatic and self.clock() < self.ready_at:
            return False
        self.finalize_decision()
        self.completed.append(dict(self.current, status=self.input_status, prediction=self.eeg_event))
        self.log("step_completed", final_text=self.current["text"])
        self.index += 1
        if self.index == len(self.steps):
            self.state = "completed"
            self.log("task_completed")
        else:
            self.decision = None
            self.decision_finalized = False
            self.presented = False
            self.input_attempted = False
            self.allowed = self.mode != "EEG-assisted"
            self.eeg_event = None
            self.input_status = "Waiting for EEG input."
        return True

    def restart(self):
        self.finalize_decision()
        self.log("restart")
        return Workflow(self.task, self.mode, self.interval, self.cooldown, self.max_reviews,
                        self.log_path.parent if self.log_path else None, self.clock,
                        self.threshold, self.min_confidence)
