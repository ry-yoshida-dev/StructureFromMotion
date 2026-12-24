from __future__ import annotations

from dataclasses import dataclass, field

from view_graph import InconsistentTrackPolicy, TrackBuilder


def _track_builder() -> TrackBuilder:
    return TrackBuilder(inconsistency_policy=InconsistentTrackPolicy.SPLIT_TRACK)


@dataclass(frozen=True)
class CorrespondenceParameters:
    """
    Which verified pairs join tracks, and how.

    Parameters
    ----------
    minimum_inlier_count : int, default 15
        Fewest inlier matches of a pair that joins tracks.
    is_panoramic_pair_used : bool, default True
        Whether the matches of pairs related by a pure rotation join tracks. Their
        matches are verified, and they link images that other pairs triangulate.
    track_builder : TrackBuilder, optional
        How the matches join tracks. Defaults to splitting tracks that see an
        image twice at their least supported match, which keeps nearly every
        correct observation.

    Raises
    ------
    ValueError
        If the minimum inlier count is not positive.
    """

    minimum_inlier_count: int = 15
    is_panoramic_pair_used: bool = True
    track_builder: TrackBuilder = field(default_factory=_track_builder)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_inlier_count < 1:
            raise ValueError(
                f"Invalid minimum inlier count: must be positive, got {self.minimum_inlier_count}."
            )
