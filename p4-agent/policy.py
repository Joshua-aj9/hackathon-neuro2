"""README 7.4 policy. Scores describe perceived problems, not correctness."""
from eeg import number


def decide(prob, confidence, quality_ok, threshold=0.80, min_confidence=0.60):
    number(prob, "prob", high=1)
    number(confidence, "confidence", high=1)
    number(threshold, "threshold", high=1)
    number(min_confidence, "min_confidence", high=1)
    if type(quality_ok) is not bool:
        raise ValueError("quality_ok must be boolean.")
    if not quality_ok or confidence < min_confidence:
        return "abstain"
    if prob >= threshold:
        return "review"
    return "continue"
