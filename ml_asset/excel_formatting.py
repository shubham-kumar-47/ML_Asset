"""Excel formatting utilities for ML Asset Accelerator."""
from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path

import packaging.version
import pandas as pd
from openpyxl.styles import (
    Alignment,
    Border,
    Font,
    NamedStyle,
    PatternFill,
    Side,
)

logger = logging.getLogger(__name__)


class ExcelFormatter:
    """Utility class providing Excel cell formatting helpers for xlsxwriter and openpyxl."""

    header_fill_color = '0194E2'
    header_text_color = 'FFFFFF'
    header_border_color = '2C3E50'
    header_text_size = 11

    cell_fill_color = 'FFFFFF'
    cell_text_color = '2C3E50'
    cell_border_color = 'BDC3C7'
    cell_text_size = 11
    # light blue
    cell_fill_color1 = 'E3F2FD'
    # light purple
    cell_fill_color2 = 'E8F5E9'
    # light grey
    cell_fill_color3 = 'F4F7FA'
    # light red
    cell_fill_color4 = 'FFEBEE'
    # light green
    cell_fill_color5 = 'E8F5E9'
    # light yellow
    cell_fill_color6 = 'FFF3E0'

    title_fill_color = '1B2A4A'
    title_text_color = 'FFFFFF'
    title_border_color = '2C3E50'
    title_text_size = 14

    alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

    def __init__(self) -> None:
        pass

    @classmethod
    def reset_header_default(cls) -> None:
        """Reset pandas Excel header formatting to defaults."""
        version = packaging.version.parse(pd.__version__)
        if version < packaging.version.parse('0.18'):
            pd.pandas.core.format = None  # type: ignore[attr-defined]
        elif version < packaging.version.parse('0.20'):
            pd.pandas.formats.format = None  # type: ignore[attr-defined]
        else:
            pd.pandas.io.formats.excel = None  # type: ignore[attr-defined]

    @staticmethod
    def generate_excel_cell_name(
        row_number: int | None,
        column_number: int,
        fix_row: bool = False,
        fix_column: bool = False,
    ) -> str:
        """Convert given row and column number to an Excel-style cell name.

        Parameters
        ----------
        row_number : int or None
            Row number (indexing starts from 1). If None, returns column letter only.
        column_number : int
            Column number (indexing starts from 1).
        fix_row : bool
            If True, row is made absolute.
        fix_column : bool
            If True, column is made absolute.
        """
        result: list[str] = []
        col = column_number
        while col:
            col, remainder = divmod(col - 1, 26)
            result.append(ExcelFormatter.alphabet[remainder])
        result = result[::-1]
        if row_number is not None:
            if fix_row:
                if fix_column:
                    return '$' + ''.join(result) + '$' + str(row_number)
                else:
                    return ''.join(result) + '$' + str(row_number)
            else:
                if fix_column:
                    return '$' + ''.join(result) + str(row_number)
                else:
                    return ''.join(result) + str(row_number)
        else:
            return ''.join(result)

    @staticmethod
    def generate_excel_range(start_cell: str, end_cell: str) -> str | None:
        """Convert given start_cell and end_cell to an Excel-style cell range.

        Parameters
        ----------
        start_cell : str
            Excel-style cell name of the first cell.
        end_cell : str
            Excel-style cell name of the last cell.
        """
        if start_cell.count('$') == end_cell.count('$'):
            start_cell_column, start_cell_row = re.findall(r'([A-Z]+)\$?([0-9]+)', start_cell)[0]
            end_cell_column, end_cell_row = re.findall(r'([A-Z]+)\$?([0-9]+)', end_cell)[0]

            start_col_num = (len(start_cell_column) - 1) * 26 + ExcelFormatter.alphabet.index(start_cell_column[-1]) + 1
            end_col_num = (len(end_cell_column) - 1) * 26 + ExcelFormatter.alphabet.index(end_cell_column[-1]) + 1
            if start_col_num <= end_col_num:
                if start_cell_row <= end_cell_row:
                    return start_cell + ':' + end_cell
        else:
            logger.warning('Invalid cell range. Please check input values again.')
            return None

    @classmethod
    def create_version(cls, base_filename: str, path: str = '') -> str:
        """Return appropriately versioned folder name so existing files are not overwritten.

        Parameters
        ----------
        base_filename : str
            Base name of the file/folder. Should NOT contain file extension.
        path : str
            Absolute path of folder in which to check for existing versions.
        """
        if path == '':
            existing_files = os.listdir()
        else:
            target_path = Path(path)
            target_path.mkdir(parents=True, exist_ok=True)
            existing_files = os.listdir(path)

        if len(existing_files) == 0:
            return base_filename + "_v1"
        else:
            existing_versions = [
                int(re.findall(r'\_v([0-9]+)', filename)[-1])
                for filename in existing_files
                if base_filename + "_" in filename
            ]
            if len(existing_versions) == 0:
                return base_filename + "_v1"
            else:
                return base_filename + "_v" + str(max(existing_versions) + 1)

    @classmethod
    def create_folder(
        cls,
        folder_name: str,
        force_delete_existing: bool = False,
        path: str = '',
    ) -> bool | None:
        """Create the required folder in the specified directory.

        Parameters
        ----------
        folder_name : str
            Name of the folder to be made.
        force_delete_existing : bool
            If True, deletes existing folder with the same name and makes a new empty folder.
        path : str
            Absolute path of folder in which to create the new folder.
        """
        if path == '':
            path = os.getcwd()

        try:
            shutil.rmtree(os.path.join(path, folder_name))
        except PermissionError:
            logger.error(
                'Folder %s already exists and is being used by another process. '
                'Please release folder from use.', folder_name
            )
            return False
        except FileNotFoundError:
            pass

        try:
            os.mkdir(os.path.join(path, folder_name))
        except PermissionError:
            logger.error('Folder %s already exists.', folder_name)
        return None

    @classmethod
    def formatting_openpyxl(cls, format_name: str = 'borders_thin') -> NamedStyle | None:
        """Return openpyxl NamedStyle for the given format name.

        Parameters
        ----------
        format_name : str
            Name of the preset format type.
        """
        if format_name == 'table_header':
            style = NamedStyle(name="table_header")
            style.font = Font(bold=True, color=ExcelFormatter.header_text_color, size=ExcelFormatter.header_text_size)
            style.fill = PatternFill("solid", fgColor=ExcelFormatter.header_fill_color)
            style.border = Border(
                top=Side(border_style="thin"),
                bottom=Side(border_style="thin"),
                left=Side(border_style="thin"),
                right=Side(border_style="thin"),
            )
            style.alignment = Alignment(horizontal="center", vertical="center")
            return style

        elif format_name == 'table_title':
            style = NamedStyle(name="table_title")
            style.font = Font(bold=True, size=ExcelFormatter.title_text_size, color=ExcelFormatter.title_text_color)
            style.fill = PatternFill("solid", fgColor=ExcelFormatter.title_fill_color)
            style.border = Border(
                top=Side(border_style="thin"),
                bottom=Side(border_style="thin"),
                left=Side(border_style="thin"),
                right=Side(border_style="thin"),
            )
            style.alignment = Alignment(horizontal="left", vertical="center")
            return style

        elif format_name == 'table_cells':
            style = NamedStyle(name="table_cells")
            style.border = Border(
                top=Side(border_style="thin"),
                bottom=Side(border_style="thin"),
                left=Side(border_style="thin"),
                right=Side(border_style="thin"),
            )
            return style

        elif format_name == 'cell_highlight1':
            style = NamedStyle(name="cell_highlight1")
            style.font = Font(bold=False, size=ExcelFormatter.cell_text_size, color=ExcelFormatter.cell_text_color)
            style.fill = PatternFill("solid", fgColor=ExcelFormatter.cell_fill_color1)
            style.border = Border(
                top=Side(border_style="thin"),
                bottom=Side(border_style="thin"),
                left=Side(border_style="thin"),
                right=Side(border_style="thin"),
            )
            return style

        else:
            return None

    @classmethod
    def formatting_xlsxwriter(cls, format_name: str = 'cell_odd') -> dict | None:
        """Return xlsxwriter format dictionary for the given format name.

        Parameters
        ----------
        format_name : str
            Name of the preset format type.
        """
        if format_name == 'round0':
            return {'num_format': '0'}

        if format_name == 'round1':
            return {'num_format': '0.0'}

        if format_name == 'round2':
            return {'num_format': '0.00'}

        elif format_name == 'round3':
            return {'num_format': '0.000'}

        elif format_name == 'percsign':
            return {'num_format': '0.00\\%'}

        elif format_name == 'percsignmultipled':
            return {'num_format': '0.00%'}

        elif format_name == 'border1':
            return {
                'bottom': 1, 'top': 5, 'left': 1, 'right': 1,
                'top_color': ExcelFormatter.title_text_color,
            }

        elif format_name == 'border2':
            return {
                'bottom': 5, 'top': 1, 'left': 1, 'right': 1,
                'top_color': ExcelFormatter.title_text_color,
            }

        elif format_name == 'cell_anomaly_bad':
            return {
                'font_size': ExcelFormatter.cell_text_size,
                'bg_color': '#' + ExcelFormatter.cell_fill_color4,
                'bottom': 1, 'top': 1, 'left': 1, 'right': 1,
            }

        elif format_name == 'cell_anomaly_good':
            return {
                'font_size': ExcelFormatter.cell_text_size,
                'bg_color': '#' + ExcelFormatter.cell_fill_color5,
                'bottom': 1, 'top': 1, 'left': 1, 'right': 1,
            }

        elif format_name == 'table_title':
            return {
                'bold': True,
                'font_color': '#' + ExcelFormatter.title_text_color,
                'font_size': ExcelFormatter.title_text_size,
                'bg_color': '#' + ExcelFormatter.title_fill_color,
                'bottom': 1, 'top': 1, 'left': 1, 'right': 1,
            }

        elif format_name == 'table_header':
            return {
                'bold': True,
                'font_color': '#' + ExcelFormatter.header_text_color,
                'font_size': ExcelFormatter.header_text_size,
                'bg_color': '#' + ExcelFormatter.header_fill_color,
                'bottom': 1, 'top': 1, 'left': 1, 'right': 1,
            }

        elif format_name == 'cell_even':
            return {
                'font_size': ExcelFormatter.cell_text_size,
                'bg_color': '#' + ExcelFormatter.cell_fill_color3,
                'bottom': 1, 'top': 1, 'left': 1, 'right': 1,
            }

        elif format_name == 'cell_odd':
            return {'bottom': 1, 'top': 1, 'left': 1, 'right': 1}

        elif format_name == 'cell_highlight1':
            return {'bottom': 1, 'top': 1, 'left': 1, 'right': 1, 'bg_color': '#' + ExcelFormatter.cell_fill_color1}
        elif format_name == 'cell_highlight2':
            return {'bottom': 1, 'top': 1, 'left': 1, 'right': 1, 'bg_color': '#' + ExcelFormatter.cell_fill_color2}
        elif format_name == 'cell_highlight3':
            return {'bottom': 1, 'top': 1, 'left': 1, 'right': 1, 'bg_color': '#' + ExcelFormatter.cell_fill_color3}
        elif format_name == 'cell_highlight4':
            return {'bg_color': '#' + ExcelFormatter.cell_fill_color4}
        elif format_name == 'cell_highlight5':
            return {'bg_color': '#' + ExcelFormatter.cell_fill_color5}
        elif format_name == 'cell_highlight6':
            return {'bg_color': '#' + ExcelFormatter.cell_fill_color6}
        elif format_name == 'align_centre':
            return {'align': 'center'}

        else:
            return None
