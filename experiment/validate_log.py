import json
import sys
from pathlib import Path


def validate(log_path):
    stimuli_path = Path(__file__).with_name("stimuli.json")
    stimuli = json.loads(stimuli_path.read_text(encoding="utf-8"))
    expected = {item["stimulus_id"]: item["objective_correct"] for item in stimuli}
    seen = set()

    with log_path.open(encoding="utf-8") as log:
        for line_number, line in enumerate(log, start=1):
            event = json.loads(line)
            stimulus_id = event["stimulus_id"]

            if stimulus_id not in expected or stimulus_id in seen:
                raise ValueError(f"Line {line_number}: unknown or repeated stimulus ID.")
            if event["objective_correct"] is not expected[stimulus_id]:
                raise ValueError(f"Line {line_number}: correctness label does not match.")
            if type(event["participant_noticed_problem"]) is not bool:
                raise ValueError(f"Line {line_number}: invalid noticed-problem response.")

            judgment = event["participant_judged_wrong"]
            if judgment is not None and type(judgment) is not bool:
                raise ValueError(f"Line {line_number}: invalid correctness judgment.")

            clarity = event["clarity_rating_1_5"]
            if type(clarity) is not int or not 1 <= clarity <= 5:
                raise ValueError(f"Line {line_number}: invalid clarity rating.")
            if event["source"] != "software_test" or event["eeg_sample_index_onset"] is not None:
                raise ValueError(f"Line {line_number}: expected a software-test event.")

            response_times = (
                event["noticed_response_elapsed_ms"],
                event["judged_wrong_response_elapsed_ms"],
                event["clarity_response_elapsed_ms"],
            )
            if any(type(value) is not int for value in response_times):
                raise ValueError(f"Line {line_number}: response times must be whole milliseconds.")
            if not 0 <= response_times[0] <= response_times[1] <= response_times[2]:
                raise ValueError(f"Line {line_number}: response times are out of order.")

            seen.add(stimulus_id)

    missing = expected.keys() - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} stimuli: {', '.join(sorted(missing))}")

    print(f"PASS: {len(seen)} software-test trials checked.")


if len(sys.argv) != 2:
    sys.exit("Usage: python3 experiment/validate_log.py PATH_TO_EVENTS_JSONL")

try:
    validate(Path(sys.argv[1]))
except (OSError, KeyError, TypeError, ValueError) as error:
    sys.exit(f"FAIL: {error}")