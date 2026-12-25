from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from ..mapper import Mapper
from ..mapper_parameters import MapperParameters
from ..reconstruction.adjustment import AdjustmentParameters, ModelAdjuster
from ..reconstruction.filtering import FilterParameters, ImageFilter, ObservationFilter
from ..reconstruction.triangulation import TrackTriangulator, TriangulationParameters
from .initialization import InitializationParameters, ModelInitializer
from .mapper import IncrementalMapper
from .next_view import NextViewParameters
from .registration import ImageRegistrar, RegistrationParameters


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
    minimum_model_size : int, default 10
        Fewest registered images of a kept model other than the first, COLMAP's
        ``min_model_size``, lowered to half the images when that is fewer, but
        not below 2 (see :meth:`IncrementalMapper.effective_minimum_model_size`).
    max_model_count : int, default 50
        Most models reconstructed, COLMAP's ``max_num_models``.
    max_model_trial_count : int, default 200
        Most models started in one pass over the images, kept or not, COLMAP's
        ``init_num_trials``.
    abandon_trial_count : int, default 30
        Failed registrations in a row after which a model below the minimum model
        size stops growing, COLMAP's ``kMinNumInitialRegTrials``.

    Raises
    ------
    ValueError
        If the minimum model size is less than 2, a model count not positive, or
        the abandon trial count negative.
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
    minimum_model_size: int = 10
    max_model_count: int = 50
    max_model_trial_count: int = 200
    abandon_trial_count: int = 30

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_model_size < 2:
            raise ValueError(
                f"Invalid minimum model size: must be at least 2, got {self.minimum_model_size}."
            )
        for name, count in (
            ("max model count", self.max_model_count),
            ("max model trial count", self.max_model_trial_count),
        ):
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")
        if self.abandon_trial_count < 0:
            raise ValueError(
                f"Invalid abandon trial count: must not be negative, got {self.abandon_trial_count}."
            )

    @override
    def build_mapper(self, seed: int = 0) -> Mapper:
        """Return an incremental mapper with these settings and ``seed``."""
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
            registrar=ImageRegistrar(parameters=self.registration, seed=seed),
            triangulator=triangulator,
            adjuster=adjuster,
            observation_filter=observation_filter,
            image_filter=ImageFilter(parameters=self.filtering),
            minimum_model_size=self.minimum_model_size,
            max_model_count=self.max_model_count,
            max_model_trial_count=self.max_model_trial_count,
            abandon_trial_count=self.abandon_trial_count,
        )
