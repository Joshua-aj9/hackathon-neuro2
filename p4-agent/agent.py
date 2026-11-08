"""Deterministic, offline scripted responses; never executes generated code."""

TASKS = {
    "Python function": [
        "Define add_numbers(a, b) with two numeric parameters. This function will return their sum.",
        "Return a + b directly:\n```python\ndef add_numbers(a, b):\n    return a + b\n```",
        "For example, add_numbers(2, 3) returns 5. Inputs are assumed to be numbers; this example does not validate types.",
    ],
    "Explain integration": [
        "Integration measures accumulation. For a nonnegative function f(x), the definite integral from a to b is the area under its curve over that interval.",
        "Divide the interval into thin strips, approximate each strip's signed area by height × width, and add them. For a continuous function, the limit as the largest strip width approaches zero gives the definite integral. Portions below the axis contribute negatively.",
        "For example, an antiderivative of f(x) = x is F(x) = x²/2. The fundamental theorem of calculus gives the integral from 0 to 2 as F(2) − F(0) = 2. An indefinite integral instead describes antiderivatives: x²/2 + C.",
    ],
}
REVISIONS = {
    "Python function": [
        "Define add_numbers(a, b), where a and b are numbers. The function's output is their sum; it does not perform input validation.",
        "Use the addition operator and return its result without conversion:\n```python\ndef add_numbers(a, b):\n    return a + b\n```\nFor numeric inputs this preserves Python's usual addition behaviour.",
        "add_numbers(2, 3) returns 5 because 2 + 3 = 5. This minimal example assumes numeric inputs; strings would concatenate, so validate inputs separately if needed.",
    ],
    "Explain integration": [
        "A definite integral measures signed accumulation over an interval. For a nonnegative function it equals area under the curve; values below the axis subtract from the total.",
        "For a continuous function on [a, b], add f(xᵢ)Δxᵢ across a partition. As the largest strip width tends to zero, these sums approach the definite integral. This is signed area, not always total geometric area.",
        "Since the derivative of x²/2 is x, integrate x from 0 to 2 by evaluating [x²/2]₀² = 2 − 0 = 2. The indefinite integral is x²/2 + C because every constant differentiates to zero.",
    ],
}


def get_steps(task="Python function"):
    return [{"step_number": i + 1, "text": text} for i, text in enumerate(TASKS[task])]


def get_revision(step_index, task="Python function"):
    return REVISIONS[task][step_index]


# Exact demo requests, matched case-insensitively with trailing punctuation ignored.
LOOP_STEPS = [
    "Define add_numbers(a, b) with two numeric inputs. We will add them by iterating over the pair.",
    "Accumulate the two inputs with a for loop:\n```python\ndef add_numbers(a, b):\n    total = 0\n    for number in (a, b):\n        total += number\n    return total\n```",
    "Calling add_numbers(2, 3) returns 5: the loop starts at 0, adds 2, then adds 3. This example assumes ordinary numeric inputs.",
]
INTUITION_STEPS = [
    "Think of integration as adding up tiny pieces to find a total, like collecting water flowing into a tank over time.",
    "Imagine cutting the area under a curve into very thin strips. Each strip contributes a little area. Adding those pieces gives the total; thinner strips make the approximation more accurate.",
    "For the curve y = x between 0 and 2, the region is a triangle with base 2 and height 2. Its area is half of 2 × 2, which is 2. Integration finds this same total by adding tiny pieces.",
]
SIMPLE = {
    "Python function": [
        "The function takes two numbers and gives back their total.",
        "The function adds the two numbers and returns the total to whoever called it.",
        "Putting in 2 and 3 gives back 5. This example expects numbers.",
    ],
    "Explain integration": INTUITION_STEPS,
}


def review(task, step_index, current_step, comment=None):
    """Small explicit scripted handler; unsupported requests are never faked."""
    request = (comment or "").strip().lower().rstrip(".!?")
    result = {"revision": None, "supported": True}
    if request in ("explain that more simply", "how does this work"):
        return dict(result, response=SIMPLE[task][step_index])
    if task == "Explain integration" and request == "why did you divide by two":
        return dict(result, response="For y = x from 0 to 2, the area is a triangle: half a rectangle with the same base and height, so we divide 2 × 2 by two. Equivalently, the derivative of x²/2 is x.")
    if task == "Python function" and request == "use a for loop instead":
        return dict(result, response=("Here is a version using a for loop." + (" If you accept it, I’ll use that approach in the remaining steps too." if step_index < 2 else "")),
                    revision=(LOOP_STEPS[1] + "\n\n" + LOOP_STEPS[2] if step_index == 2 else LOOP_STEPS[step_index]), steering="for_loop",
                    future_steps={i: text for i, text in enumerate(LOOP_STEPS) if i > step_index})
    if task == "Explain integration" and request == "focus on the mathematical intuition":
        remaining = {i: text for i, text in enumerate(INTUITION_STEPS) if i > step_index}
        response = INTUITION_STEPS[step_index]
        response += " I’ll keep the remaining explanation intuitive." if remaining else " This is the final step; there are no remaining steps to change."
        return dict(result, response=response, steering="intuition", future_steps=remaining)
    if request in ("please revise this step", "revise this step"):
        return dict(result, response="Here is a clearer version to consider.", revision=get_revision(step_index, task))
    return dict(result, supported=False, response="I can’t handle that request in this scripted demo. Try ‘Explain that more simply’ or ‘Please revise this step’. You can also continue without changing the response.")
