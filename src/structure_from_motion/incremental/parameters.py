from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..mapper import Mapper
from ..mapper_parameters import MapperParameters
from .adjustment import AdjustmentParameters, ModelAdjuster
from .filtering import FilterParameters, ObservationFilter
from .initialization import InitializationParameters, ModelInitializer
from .mapper import IncrementalMapper
from .next_view import NextViewParameters
from .registration import ImageRegistrar, RegistrationParameters
from .triangulation import TrackTriangulator, TriangulationParameters


@dataclass(frozen=True)
class IncrementalMapperParameters(MapperParameters):
    """
    Settings of incremental mapping, stage by stage, with COLMAP's defaults.

    Parameters
    ----------
    initialization : InitializationParameters, optional
        Initial pair selection and acceptance.
    next_view : NextViewParameters, optional
        Next-best-view selection.
    registration : RegistrationParameters, optional
        Absolute pose of new images.
    triangulation : TriangulationParameters, optional
        Creation, continuation, and re-triangulation of points.
    adjustment : AdjustmentParameters, optional
        Local and global bundle adjustment and their schedule.
    filtering : FilterParameters, optional
        Checks of observations and points after adjustment.
    minimum_model_size : int, default 3
        Fewest registered images of a kept model, as in COLMAP.
    max_model_count : int, default 50
        Most models reconstructed.

    Raises
    ------
    ValueError
        If the minimum model size is less than 2 or the model count not positive.
    """

    initialization: InitializationParameters = field(
        default_factory=InitializationParameters
    )
    next_view: NextViewParameters = field(default_factory=NextViewParameters)
    registration: RegistrationParameters = field(default_factory=RegistrationParameters)
    triangulation: TriangulationParameters = field(
        default_factory=TriangulationParameters
    )
    adjustment: AdjustmentParameters = field(default_factory=AdjustmentParameters)
    filtering: FilterParameters = field(default_factory=FilterParameters)
    minimum_model_size: int = 3
    max_model_count: int = 50

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_model_size < 2:
            raise ValueError(
                f"Invalid minimum model size: must be at least 2, got {self.minimum_model_size}."
            )
        if self.max_model_count < 1:
            raise ValueError(
                f"Invalid max model count: must be positive, got {self.max_model_count}."
            )

    @override
    def build_mapper(self) -> Mapper:
        """Return an incremental mapper with these settings."""
        triangulator = TrackTriangulator(parameters=self.triangulation)
        adjuster = ModelAdjuster(parameters=self.adjustment)
        observation_filter = ObservationFilter(parameters=self.filtering)
        return IncrementalMapper(
            initializer=ModelInitializer(
                parameters=self.initialization,
                triangulator=triangulator,
                adjuster=adjuster,
                observation_filter=observation_filter,
            ),
            next_view_selector=self.next_view.build_selector(),
            registrar=ImageRegistrar(parameters=self.registration),
            triangulator=triangulator,
            adjuster=adjuster,
            observation_filter=observation_filter,
            minimum_model_size=self.minimum_model_size,
            max_model_count=self.max_model_count,
        )
