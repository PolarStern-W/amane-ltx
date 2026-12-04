"""reproject underscore ltx media file mosaic as ltx

Revision ID: 15585624e453
Revises: eb1e988cf252
Create Date: 2026-12-05 02:41:12.000000

文件名 `_LTX` 与 `-LTX` 一样是独立的 LTX 标记. 上游曾把 `_LTX` 并入「破解」
(140a67ab3526), 这里按当前 parse_file_info 把这类行重算回 LTX; 谓词只看文件名,
其它行保持原值.
"""

import re
from collections.abc import Sequence
from pathlib import Path

from alembic import op
from sqlalchemy import text

from amane.parsing import parse_file_info

# revision identifiers, used by Alembic.
revision: str = "15585624e453"
down_revision: str | None = "eb1e988cf252"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LTX_MARKER = re.compile(r"_LTX(?![A-Z0-9])")


def upgrade() -> None:
    conn = op.get_bind()
    rows = conn.execute(text("SELECT id, path FROM media_files")).all()
    for row_id, path in rows:
        if _LTX_MARKER.search(Path(path).stem.upper()) is None:
            continue
        info = parse_file_info(path)
        conn.execute(
            text("UPDATE media_files SET mosaic = :mosaic WHERE id = :id"),
            {"mosaic": info.mosaic.name if info.mosaic is not None else None, "id": row_id},
        )


def downgrade() -> None:
    pass
