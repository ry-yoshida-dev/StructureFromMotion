from __future__ import annotations

from dataclasses import dataclass, field

from view_graph import InconsistentTrackPolicy, TrackBuilder


def _track_builder() -> TrackBuilder:
    return TrackBuilder(inconsistency_policy=InconsistentTrackPolicy.SPLIT_TRACK)


@dataclass(frozen=True)
class CorrespondenceParameters:
    """
    Which verified pairs join tracks, and how.

    Every verified pair already has the minimum inlier count of
    ``TwoViewParameters``, which is the single threshold on the matches of a pair.

    Parameters
    ----------
    is_panoramic_pair_used : bool, default True
        Whether the matches of pairs related by a pure rotation join tracks. Their
        matches are verified, and they link images that other pairs triangulate.
    track_builder : TrackBuilder, optional
        How the matches join tracks. Defaults to splitting tracks that see an
        image twice at their least supported match, which keeps nearly every
        correct observation.
    """

    is_panoramic_pair_used: bool = True
    track_builder: TrackBuilder = field(default_factory=_track_builder)
