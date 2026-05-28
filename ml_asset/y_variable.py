"""Y Variable analysis module for ML Asset Accelerator.

This module performs Roll Rate & Vintage calculation for Y Variable analysis.
Roll Rate examines the movement of accounts between delinquency states over time.
Vintage groups loans by origination time and analyzes performance over time.
"""
from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ml_asset.excel_formatting import ExcelFormatter as ef
from ml_asset.config import MLAssetConfig

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


class YVariable:
    """Y Variable analysis including Roll Rate and Vintage calculations."""

    # Formats - xlsxwriter
    round0 = ef.formatting_xlsxwriter(format_name='round0')
    round2 = ef.formatting_xlsxwriter(format_name='round2')
    round3 = ef.formatting_xlsxwriter(format_name='round3')
    percsign = ef.formatting_xlsxwriter(format_name='percsign')
    cell_highlight1 = ef.formatting_xlsxwriter(format_name='cell_highlight1')
    cell_highlight2 = ef.formatting_xlsxwriter(format_name='cell_highlight2')
    cell_anomaly_bad = ef.formatting_xlsxwriter(format_name='cell_anomaly_bad')
    table_header = ef.formatting_xlsxwriter(format_name='table_header')
    table_title = ef.formatting_xlsxwriter(format_name='table_title')
    cell_even = ef.formatting_xlsxwriter(format_name='cell_even')
    cell_odd = ef.formatting_xlsxwriter(format_name='cell_odd')
    align_centre = ef.formatting_xlsxwriter(format_name='align_centre')
    border1 = ef.formatting_xlsxwriter(format_name='border1')

    def __init__(self, output_dir: Path | None = None) -> None:
        """Initialize YVariable analysis.

        Parameters
        ----------
        output_dir : Path or None
            Output directory. If None, uses config default.
        """
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "YVariable"
        self._save_directory = output_dir
        self._save_directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ensure_directories(cls, output_dir: Path | None = None) -> Path:
        """Create output directories if they don't exist."""
        if output_dir is None:
            config = MLAssetConfig()
            output_dir = config.output_dir / "YVariable"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def __roll_rate(
        self,
        data: pd.DataFrame,
        m1: int,
        m2: int,
        target_variable: str,
        dpd_var: str,
        mob_column: str,
    ) -> pd.DataFrame:
        """Calculate roll rate between two MOB periods.

        Parameters
        ----------
        data : DataFrame
            Input data containing DPD and MOB information.
        m1 : int
            First MOB period.
        m2 : int
            Second MOB period.
        target_variable : str
            Account identifier column name.
        dpd_var : str
            DPD variable column name.
        mob_column : str
            MOB column name.
        """
        if None in data:
            raise ValueError('Please provide the required arguments.')

        bins = [-np.inf, 0, 60, 90, 120, 150, 180, 99999]
        labels = ['0', '1', '2', '3', '4', '5', '6']

        data['DPD_Bucket'] = pd.cut(data[dpd_var], bins=bins, labels=labels)

        # subset the given dataset according to months
        mob_1, mob_2 = data[data[mob_column] == m1], data[data[mob_column] == m2]

        # join the subset based on the target variable
        mob_x, mob_y = mob_column + '_x', mob_column + '_y'
        tmp_df = pd.merge(mob_1, mob_2, on=target_variable, how='left')[
            [mob_x, mob_y, 'DPD_Bucket_x', 'DPD_Bucket_y']
        ]

        tmp_df['DPD_Bucket_x'] = tmp_df['DPD_Bucket_x'].astype(str).str.replace('nan', 'NULL')
        tmp_df['DPD_Bucket_y'] = tmp_df['DPD_Bucket_y'].astype(str).str.replace('nan', 'NULL')

        # apply crosstab to DPD_Buckets
        table = pd.crosstab(
            tmp_df['DPD_Bucket_x'], tmp_df['DPD_Bucket_y'],
            dropna=False, margins=True, margins_name='Grand Total',
        )
        table.index.name = 'SumOfCount'
        # Total Live
        table['Total Live'] = np.subtract(table['Grand Total'], table['NULL'])

        table_res = table[[ele for ele in table.columns.tolist() if ele.isnumeric()]]

        # Roll Back
        table['Roll Back %'] = np.round(
            np.divide(np.sum(np.tril(table_res, k=-1), axis=1), table['Total Live'].values) * 100, 2
        )

        # Roll Forward
        table['Roll Forward %'] = np.round(
            np.divide(np.sum(np.triu(table_res, k=1), axis=1), table['Total Live'].values) * 100, 2
        )

        # Same Bucket
        table['Same Bucket %'] = np.round(
            np.divide(np.diag(table), table['Total Live'].values) * 100, 2
        )

        # Net Forward
        table['Net Forward %'] = np.round(
            np.divide(np.sum(np.triu(table_res, k=0), axis=1), table['Total Live'].values) * 100, 2
        )
        table['Net Forward %'].iloc[0] = table['Roll Forward %'].iloc[0]

        # Cleaning Up Unnecessary Values
        table.iloc[-1:, -5:] = ' '
        return table

    def roll_rate(
        self,
        data: pd.DataFrame,
        target_variable: str,
        dpd_var: str,
        mob_column: str,
        mob_bucket: list[list[int]] | None = None,
        logo_path: str | None = None,
    ) -> None:
        """Calculate roll rate analysis and save to Excel.

        Parameters
        ----------
        data : DataFrame
            Input data with DPD and MOB columns.
        target_variable : str
            Account identifier column name.
        dpd_var : str
            DPD variable column name.
        mob_column : str
            MOB column name.
        mob_bucket : list of [int, int] pairs
            MOB period pairs to analyze.
        logo_path : str or None
            Path to logo image file.
        """
        if mob_bucket is None:
            mob_bucket = [[2, 4], [2, 6], [4, 6], [4, 8], [4, 10], [6, 8], [6, 10], [6, 12]]

        ef.reset_header_default()
        filename = 'Roll Rate'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'

        output_path = self._save_directory / filename
        with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
            workbook = writer.book
            format_table_title = workbook.add_format(self.table_title)
            format_table_header = workbook.add_format(self.table_header)

            start_row = 6
            for m1, m2 in mob_bucket:
                res = self.__roll_rate(data, m1, m2, target_variable, dpd_var, mob_column)
                res.to_excel(writer, sheet_name='Roll Rate', startrow=start_row, startcol=1)
                worksheet = writer.sheets['Roll Rate']
                worksheet.conditional_format(
                    ef.generate_excel_cell_name(row_number=start_row, column_number=2, fix_row=True)
                    + ':' + ef.generate_excel_cell_name(row_number=start_row, column_number=len(res.columns) + 2, fix_row=True),
                    {'type': 'no_blanks', 'format': format_table_header},
                )
                worksheet.conditional_format(
                    ef.generate_excel_cell_name(row_number=start_row + 1, column_number=2, fix_row=True)
                    + ':' + ef.generate_excel_cell_name(row_number=start_row + 1, column_number=len(res.columns) + 2, fix_row=True),
                    {'type': 'no_blanks', 'format': format_table_title},
                )
                worksheet.conditional_format(
                    ef.generate_excel_cell_name(row_number=start_row + 1 + res.shape[0], column_number=2, fix_row=True)
                    + ':' + ef.generate_excel_cell_name(row_number=start_row + 1 + res.shape[0], column_number=len(res.columns) + 2, fix_row=True),
                    {'type': 'no_blanks', 'format': format_table_title},
                )
                worksheet.write_string(start_row - 1, 1, 'M' + str(m1) + '-' + 'M' + str(m2))
                start_row += (res.shape[0] + 3)

            worksheet = writer.sheets['Roll Rate']
            worksheet.hide_gridlines(2)
            if logo_path and os.path.isfile(logo_path):
                worksheet.insert_image(ef.generate_excel_cell_name(row_number=2, column_number=2), logo_path)

        logger.info("Roll Rate analysis saved to %s", output_path)

    def vintage(
        self,
        data: pd.DataFrame,
        target_variable: str,
        subset_on: str,
        mob_var: str,
        threshold: float,
        target_column: str,
        logo_path: str | None = None,
    ) -> pd.DataFrame:
        """Perform vintage analysis and save to Excel.

        Parameters
        ----------
        data : DataFrame
            Input data.
        target_variable : str
            Target variable column name for filtering.
        subset_on : str
            Column to subset/group on.
        mob_var : str
            MOB variable column name.
        threshold : float
            Threshold value for filtering target_variable.
        target_column : str
            Column for pivot grouping.
        logo_path : str or None
            Path to logo image file.

        Returns
        -------
        DataFrame
            Vintage analysis pivot table.
        """
        data = data[data[target_variable] >= threshold]
        data.sort_values([mob_var], ascending=True, inplace=True)
        data.drop_duplicates(subset=subset_on, keep='first', inplace=True)
        result = data.groupby([mob_var, target_column])[[subset_on]].count().reset_index().pivot(
            index=mob_var, columns=target_column, values=subset_on
        )
        result['Overall'] = result.sum(1)
        result = result.fillna(0)

        # Save formatted excel file
        ef.reset_header_default()
        filename = 'Vintage'
        filename = ef.create_version(base_filename=filename, path=str(self._save_directory))
        filename += '.xlsx'

        output_path = self._save_directory / filename
        with pd.ExcelWriter(str(output_path), engine='xlsxwriter') as writer:
            workbook = writer.book
            format_table_title = workbook.add_format(self.table_title)
            result.to_excel(writer, sheet_name='Vintage', startrow=5, startcol=1, index=True)
            worksheet = writer.sheets['Vintage']
            worksheet.hide_gridlines(2)
            worksheet.conditional_format(
                ef.generate_excel_cell_name(row_number=6, column_number=2, fix_row=True, fix_column=True)
                + ':' + ef.generate_excel_cell_name(row_number=6, column_number=len(result.columns) + 2, fix_row=True, fix_column=True),
                {'type': 'no_blanks', 'format': format_table_title},
            )
            if logo_path and os.path.isfile(logo_path):
                worksheet.insert_image(ef.generate_excel_cell_name(row_number=2, column_number=2), logo_path)

        logger.info("Vintage analysis saved to %s", output_path)
        return result
