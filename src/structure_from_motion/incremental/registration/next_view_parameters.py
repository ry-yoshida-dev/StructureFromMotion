from __future__ import annotations

from dataclasses import dataclass

from .next_view_method import NextViewMethod
from .next_view_selector import NextViewSelector
from .next_view_selectors import (
    VisibilityPyramidNextViewSelector,
    VisiblePointCountNextViewSelector,
    VisiblePointRatioNextViewSelector,
)


@dataclass(frozen=True)
class NextViewParameters:
    """
    Settings of the next-best-view selection.

    Parameters
    ----------
    method : NextViewMethod, default NextViewMethod.VISIBILITY_PYRAMID
        How candidates are ranked.
    pyramid_level_count : int, default 6
        Levels of the visibility pyramid, used by ``VISIBILITY_PYRAMID``.

    Raises
    ------
    ValueError
        If the level count is not in [1, 16].
    """

    method: NextViewMethod = NextViewMethod.VISIBILITY_PYRAMID
    pyramid_level_count: int = 6

    def __post_init__(self) -> None:
        """Validate the settings by building the selector."""
        _ = self.build_selector()

    def build_selector(self) -> NextViewSelector:
        """Return the selector of the configured method."""
        match self.method:
            case NextViewMethod.VISIBILITY_PYRAMID:
                return VisibilityPyramidNextViewSelector(
                    level_count=self.pyramid_level_count
                )
            case NextViewMethod.VISIBLE_POINT_COUNT:
                return VisiblePointCountNextViewSelector()
            case NextViewMethod.VISIBLE_POINT_RATIO:
                return VisiblePointRatioNextViewSelector()
