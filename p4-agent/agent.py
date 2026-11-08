"""Fixed scripted agent and mock binary EEG labels for the P4 demo."""


def get_steps():
    return [
        {
            "step_number": 1,
            "text": "Step 1: Define a function called add_numbers that accepts two numbers.",
            "eeg_label": "no_error_so_far",
        },
        {
            "step_number": 2,
            "text": "Step 2: The function should add the two inputs and return the result.",
            "eeg_label": "error_detected",
        },
        {
            "step_number": 3,
            "text": "Step 3: Example: add_numbers(2, 3) returns 5.",
            "eeg_label": "no_error_so_far",
        },
    ]


def get_revision(step_index):
    revisions = {
        0: "Step 1: Define add_numbers(a, b) with two numeric parameters.",
        1: "Step 2: Return a + b directly, without unnecessary conversion or extra logic.",
        2: "Step 3: Calling add_numbers(2, 3) returns 5 because 2 + 3 = 5.",
    }
    return revisions[step_index]
