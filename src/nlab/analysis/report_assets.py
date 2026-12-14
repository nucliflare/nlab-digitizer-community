"""Image rendering and logo lookup shared by the MCA and PSD reports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import cast

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _figure_png(figure: Figure) -> BytesIO:
    FigureCanvasAgg(figure)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=150, facecolor="white")
    output.seek(0)
    return output


def _load_logo() -> bytes:
    source_logo = Path(__file__).resolve().parents[3] / "resources" / "ewt.png"
    if source_logo.is_file():
        return source_logo.read_bytes()
    try:
        from PySide6.QtCore import QFile, QIODevice

        resource = QFile(":/ewt.png")
        if resource.open(QIODevice.OpenModeFlag.ReadOnly):
            try:
                return cast(bytes, resource.readAll().data())
            finally:
                resource.close()
    except ImportError:
        pass
    raise OSError("The EWT logo resource is unavailable")
