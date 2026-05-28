"""Shared pytest fixtures for ML Asset test suite."""
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_credit_data():
    """Generate synthetic credit scoring dataset."""
    np.random.seed(42)
    n = 500
    data = pd.DataFrame({
        'id': range(1, n + 1),
        'age': np.random.randint(18, 70, n),
        'income': np.random.lognormal(10, 1, n),
        'debt_ratio': np.random.uniform(0, 1, n),
        'credit_score': np.random.randint(300, 850, n),
        'num_accounts': np.random.randint(0, 20, n),
        'delinquency_count': np.random.randint(0, 5, n),
        'loan_amount': np.random.lognormal(9, 0.5, n),
        'employment_years': np.random.randint(0, 40, n),
        'category_a': np.random.choice(['A', 'B', 'C'], n),
        'category_b': np.random.choice(['X', 'Y', 'Z', 'W'], n),
    })
    # Create binary target correlated with features
    prob = 1 / (1 + np.exp(-(data['debt_ratio'] * 2 + data['delinquency_count'] * 0.5 - 1.5)))
    data['target'] = (np.random.random(n) < prob).astype(int)
    return data


@pytest.fixture
def sample_roll_rate_data():
    """Generate synthetic data for roll rate analysis."""
    np.random.seed(42)
    n = 1000
    accounts = np.repeat(range(1, 201), 5)
    mobs = np.tile([2, 4, 6, 8, 10], 200)
    dpd = np.random.choice([0, 30, 60, 90, 120, 180], n, p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    return pd.DataFrame({
        'LoanAccountNo': accounts,
        'MOB': mobs,
        'AccountDPD': dpd,
    })


@pytest.fixture
def train_test_split_data(sample_credit_data):
    """Return train/test split of credit data."""
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(
        sample_credit_data, test_size=0.25, random_state=42,
        stratify=sample_credit_data['target'],
    )
    return train, test


@pytest.fixture
def tmp_output_dir(tmp_path):
    """Provide a temporary output directory for tests."""
    output = tmp_path / "results"
    output.mkdir()
    return output
