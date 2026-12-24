from enum import Enum


class MatchScoring(Enum):
    """What the scores of the matches of a synthetic scene tell."""

    INFORMATIVE = "informative"
    """Correct matches tend to score higher than wrong ones."""
    UNINFORMATIVE = "uninformative"
    """Correct and wrong matches score alike."""
    ABSENT = "absent"
    """The matches have no scores."""
