from collections.abc import Mapping
from typing import NotRequired, TypedDict

from torch import Tensor


class TileMetadata(TypedDict):
    """Metadata for a tile, including its slide ID and coordinates."""

    slide_id: str
    x: int
    y: int


type TilesPredictSample = tuple[Tensor, TileMetadata]


class SlideMetadata(TypedDict):
    """Metadata for a slide-level MIL sample."""

    slide_id: str


class LevelSpec(TypedDict):
    """One pyramid level's data card: physical facts + embedding locations.

    Authored once per preprocessing artifact (a ``configs/data/tiled/*.yaml`` card).
    The embeddings come from ONE of two sources:

    * ``uris`` — maps ``split -> embedding artifact URI`` (``train``/``val``/``test``),
      pointing at physically separate pre-split artifacts produced by
      ``scripts/preprocessing/split_dataset.py``.
    * ``root_dir`` — a local directory holding every slide's ``<stem>.parquet`` in one
      place (NOT pre-split). Used when the embeddings live on a mounted filesystem
      instead of MLflow; the dataset then applies the ``split`` column of
      ``data_mapping.csv`` itself.

    ``raw_uris`` (optional) maps ``split -> raw-tile artifact URI``.
    """

    mpp: float
    tile_extent: int
    uris: NotRequired[Mapping[str, str]]
    root_dir: NotRequired[str]


# ── Single-level types (always shipped) ──────────────────────────────────────
type Bag = Tensor
"""A bag of per-slide items: tile features ``(N, D)`` or raw tiles ``(N, C, H, W)``."""

type MILSample = tuple[Bag, Tensor, SlideMetadata]
"""A single-level slide-level training sample: ``(bag, label, metadata)``."""


# ── Multilevel types (comment out this block to ship single-level only) ───────
# Nothing single-level references these; the multilevel dataset/aggregator are the
# only consumers, so removing/commenting them here + their imports drops multilevel.
# type Region = dict[int, Tensor]
# """One aligned multi-scale region: level -> that level's tiles ``(K_level, D)``.

# For example ``{3: (1, D), 2: (4, D)}`` is one coarse level-3 tile with the four
# level-2 tiles that zoom into the same footprint.
# """

# type MultiScaleBag = list[Region]
# """A slide as a list of aligned multi-scale regions (variable length)."""

# type MultiScaleSample = tuple[MultiScaleBag, Tensor, SlideMetadata]
# """A multi-scale slide-level training sample: ``(regions, label, metadata)``."""
