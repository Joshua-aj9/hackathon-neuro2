import json
import random
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def ask(question, valid_answers):
    answer = input(question).strip().lower()
    while answer not in valid_answers:
        answer = input("Try again. " + question).strip().lower()
    return answer


stimuli_path = Path(__file__).with_name("stimuli.json")
with stimuli_path.open(encoding="utf-8") as file:
    stimuli = json.load(file)

rng = random.Random(42)
for start in range(0, len(stimuli), 4):
    block = stimuli[start:start + 4]
    rng.shuffle(block)
    stimuli[start:start + 4] = block
session_id = uuid4().hex
log_path = Path(mkdtemp(prefix="neural-critic-test-")) / "events.jsonl"
metadata_path = log_path.with_name("session_metadata.json")
metadata = {
    "session_id": session_id,
    "participant_id": "test-user",
    "source": "software_test",
    "random_seed": 42,
    "block_size": 4,
    "planned_trial_count": len(stimuli),
    "stimulus_order": [stimulus["stimulus_id"] for stimulus in stimuli],
}
metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

print("Read each proposed solution and answer three questions about it.")
input("Press Enter to start.")

with log_path.open("w", encoding="utf-8") as log:
    for number, stimulus in enumerate(stimuli, start=1):
        trial_id = f"{session_id}-trial-{number:03d}"

        print(f"\nExample {number} of {len(stimuli)}")
        print(stimulus["prompt"])
        print(stimulus["step_text"], flush=True)
        onset_utc = utc_now()
        onset_clock = monotonic()

        noticed = ask("Did you notice a problem? (y/n) ", ("y", "n"))
        noticed_elapsed_ms = round((monotonic() - onset_clock) * 1000)
        judged_wrong = ask("Was the solution wrong? (y/n/unsure) ", ("y", "n", "unsure"))
        judged_wrong_elapsed_ms = round((monotonic() - onset_clock) * 1000)
        clarity = ask("How clear was it? (1 = very unclear, 5 = very clear) ", ("1", "2", "3", "4", "5"))
        clarity_elapsed_ms = round((monotonic() - onset_clock) * 1000)
        event = {
            "event_id": f"{trial_id}-step-01",
            "participant_id": "test-user",
            "session_id": session_id,
            "trial_id": trial_id,
            "step_index": 1,
            "stimulus_id": stimulus["stimulus_id"],
            "step_text": stimulus["step_text"],
            "objective_correct": stimulus["objective_correct"],
            "stimulus_onset_utc": onset_utc,
            "eeg_sample_index_onset": None,
            "participant_noticed_problem": noticed == "y",
            "noticed_response_elapsed_ms": noticed_elapsed_ms,
            "participant_judged_wrong": {"y": True, "n": False, "unsure": None}[judged_wrong],
            "clarity_rating_1_5": int(clarity),
            "judged_wrong_response_elapsed_ms": judged_wrong_elapsed_ms,
            "clarity_response_elapsed_ms": clarity_elapsed_ms,
            "rating_time_utc": utc_now(),
            "source": "software_test"
        }
        log.write(json.dumps(event) + "\n")
        log.flush()

        

print(f"\nFinished. Saved the test log to:\n{log_path}")
print(f"Session metadata:\n{metadata_path}")
