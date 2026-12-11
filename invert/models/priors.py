"""Spatial simulation presets shared by AutoInverse and Evaluation."""

from dataclasses import dataclass
from enum import Enum

from ..simulate.config import SimulationConfig


@dataclass(frozen=True)
class SpatialPrior:
    name: str
    description: str
    n_sources: tuple[int, int]
    n_orders: tuple[int, int]

    @property
    def sim_params(self):
        config = SimulationConfig(n_sources=self.n_sources, n_orders=self.n_orders)
        return config.model_dump(
            include={
                "n_sources",
                "n_orders",
                "amplitude_range",
                "n_timepoints",
                "snr_range",
            }
        )


class PriorEnum(Enum):
    DIPOLE = SpatialPrior("dipole", "Focal point sources", (1, 5), (0, 0))
    PATCH = SpatialPrior("patch", "Moderately extended patches", (1, 10), (1, 3))
    BROAD = SpatialPrior("broad", "Broad distributed sources", (2, 10), (3, 7))
    NOPRIOR = SpatialPrior(
        "noprior", "Mixture of point and extended sources", (1, 10), (0, 7)
    )

    @classmethod
    def from_string(cls, value):
        aliases = {
            "focal": "dipole",
            "sparse": "dipole",
            "localized": "dipole",
            "moderate": "patch",
            "distributed": "patch",
            "widespread": "broad",
            "extended": "broad",
            "diffuse": "broad",
            "none": "noprior",
            "uninformed": "noprior",
            "default": "noprior",
        }
        key = str(value).strip().lower()
        try:
            return cls[aliases.get(key, key).upper()]
        except KeyError as exc:
            raise ValueError(
                f"Unknown source prior {value!r}. Choose from {cls.get_valid_strings()}"
            ) from exc

    @classmethod
    def validate_prior(cls, value):
        return value if isinstance(value, cls) else cls.from_string(value)

    @classmethod
    def get_valid_strings(cls):
        return [member.value.name for member in cls]
