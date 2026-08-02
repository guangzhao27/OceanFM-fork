from src.data.dataset import _match_level_selection


def test_match_level_selection_supports_hpa_to_pa_scaling():
    level_values_pa = [100000.0, 85000.0, 60000.0, 40000.0, 25000.0, 15000.0, 7000.0, 3000.0, 1000.0]
    desired_hpa = [1000, 850, 600, 400, 250, 150, 70, 30, 10]

    selected_levels, selected_isel = _match_level_selection(level_values_pa, desired_hpa)

    assert tuple(selected_levels) == tuple(level_values_pa)
    assert selected_isel == list(range(9))
