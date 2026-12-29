"""
table_grid_types.py

Shared dataclass of the table recognition result.

CellInfo is the cell level result of ViGraphTable: one CellInfo per table cell.
The grid line based GridPrediction of the removed legacy extractors (V1, V1A,
V2, V5) no longer exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# CellInfo
# ---------------------------------------------------------------------------

@dataclass
class CellInfo:
    """
    One table cell.

    bbox_idx  : index of the first node of the cell (an index into the
                group["indicies"] list after ViGraph remaps it).
    row_start : 0-based inclusive start row.
    row_end   : 0-based exclusive end row   (row_span = row_end - row_start).
    col_start : 0-based inclusive start col.
    col_end   : 0-based exclusive end col   (col_span = col_end - col_start).
    row       : canonical grid row for direct table indexing (== row_start).
    col       : canonical grid col for direct table indexing (== col_start).
    text      : joined text of all nodes of the cell.

    bbox_indices : indices of every input node that belongs to the cell.
    column_header, row_header, row_section, fillable : header flags of the cell
                   (Docling definition).  None means "unknown" (the model has
                   no flag head), False means "not set".
    bbox         : optional [x0, y0, x1, y1] of the cell in page points (union
                   of its nodes).  The html generator uses it to absorb empty
                   header columns.
    """

    bbox_idx  : int
    row_start : int
    row_end   : int
    col_start : int
    col_end   : int
    row       : int = 0
    col       : int = 0
    text      : str = ""
    bbox_indices  : list = field(default_factory=list)
    column_header : Optional[bool] = None
    row_header    : Optional[bool] = None
    row_section   : Optional[bool] = None
    fillable      : Optional[bool] = None
    bbox          : Optional[list] = None

    @property
    def row_span(self) -> int:
        return self.row_end - self.row_start

    @property
    def col_span(self) -> int:
        return self.col_end - self.col_start

    @property
    def is_header(self) -> Optional[bool]:
        """True for a column header cell, None if the flags are unknown."""
        return self.column_header
