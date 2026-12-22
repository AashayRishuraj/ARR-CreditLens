import pandas as pd
from src.data.preprocessing import TARGET


def test_target_name_is_expected():
    assert TARGET == "default.payment.next.month"


def test_target_is_binary_on_valid_sample():
    sample = pd.DataFrame({TARGET: [0, 1, 0, 1]})
    assert set(sample[TARGET].unique()) == {0, 1}
