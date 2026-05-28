"""Tests for the y_variable module."""
import numpy as np
import pandas as pd
import pytest

from ml_asset.y_variable import YVariable


class TestRollRate:
    """Test roll rate analysis."""

    def test_roll_rate(self, sample_roll_rate_data, tmp_output_dir):
        """Verify roll rate table structure."""
        yv = YVariable(output_dir=tmp_output_dir / "YVariable")
        yv.roll_rate(
            data=sample_roll_rate_data.copy(),
            target_variable='LoanAccountNo',
            dpd_var='AccountDPD',
            mob_column='MOB',
            mob_bucket=[[2, 4], [4, 6]],
        )

        # Verify output file was created
        output_files = list((tmp_output_dir / "YVariable").glob("Roll Rate*.xlsx"))
        assert len(output_files) > 0


class TestVintage:
    """Test vintage analysis."""

    def test_vintage(self, tmp_output_dir):
        """Verify vintage output columns."""
        np.random.seed(42)
        n = 500
        data = pd.DataFrame({
            'LoanAccountNo': range(1, n + 1),
            'MOB': np.random.choice([3, 6, 9, 12, 15, 18], n),
            'AccountDPD': np.random.choice([0, 30, 60, 90, 120], n, p=[0.6, 0.15, 0.1, 0.1, 0.05]),
            'BucketType': np.random.choice(['Type1', 'Type2', 'Type3'], n),
        })

        yv = YVariable(output_dir=tmp_output_dir / "YVariable")
        result = yv.vintage(
            data=data.copy(),
            target_variable='AccountDPD',
            subset_on='LoanAccountNo',
            mob_var='MOB',
            threshold=30,
            target_column='BucketType',
        )

        # Should return a DataFrame
        assert isinstance(result, pd.DataFrame)
        assert 'Overall' in result.columns
        assert len(result) > 0

        # Verify output file was created
        output_files = list((tmp_output_dir / "YVariable").glob("Vintage*.xlsx"))
        assert len(output_files) > 0
