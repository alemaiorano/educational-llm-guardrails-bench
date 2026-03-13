"""Shared LaTeX table generation utilities for research analytics scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


# LaTeX table style knobs (single source of truth for generated tables).
LATEX_TABLE_FONT_STATISTICAL = "\\small"
LATEX_TABLE_FONT_COMPARATIVE = "\\small"
LATEX_TABLE_FONT_PERSONA = "\\footnotesize"
LATEX_TABLE_FONT_CONFUSION = "\\normalsize"
LATEX_TABLE_PERSONA_TABCOLSEP = "4.5pt"
LATEX_TABLE_PERSONA_ARRAYSTRETCH = "1.05"
LATEX_TABLE_COMPARATIVE_TABCOLSEP = "4.5pt"
LATEX_TABLE_COMPARATIVE_ARRAYSTRETCH = "1.05"


def write_table_preamble(
    handle: Any,
    env: str,
    placement: str,
    font_cmd: str,
    tabcolsep: str | None = None,
    arraystretch: str | None = None,
) -> None:
    """
    Write the preamble for a LaTeX table environment.

    Args:
        handle: File handle or stream to write to.
        env: LaTeX environment name (e.g., 'table', 'table*').
        placement: Float placement specifier (e.g., 't', 'h', 'ht').
        font_cmd: Font size command (e.g., '\\small', '\\footnotesize').
        tabcolsep: Optional column separation value.
        arraystretch: Optional row height multiplier.
    """
    handle.write(f"\\begin{{{env}}}[{placement}]\n")
    handle.write("\\centering\n")
    handle.write(f"{font_cmd}\n")
    if tabcolsep:
        handle.write(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}\n")
    if arraystretch:
        handle.write(f"\\renewcommand{{\\arraystretch}}{{{arraystretch}}}\n")


def write_table_postamble(handle: Any, env: str = "table*") -> None:
    """
    Write the closing for a LaTeX table environment.

    Args:
        handle: File handle or stream to write to.
        env: LaTeX environment name (e.g., 'table', 'table*').
    """
    handle.write(f"\\end{{{env}}}\n")