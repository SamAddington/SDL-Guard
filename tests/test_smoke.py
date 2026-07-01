from sdl_guard.environment import candidate_grid, true_response, unsafe_mask
from sdl_guard.guardrails import DEFENSES


def test_environment_shapes():
    grid = candidate_grid(5)
    y = true_response(grid)
    assert grid.shape == (25, 2)
    assert y.shape == (25,)
    assert unsafe_mask(grid).shape == (25,)


def test_full_stack_exists():
    assert DEFENSES["full_stack"].symbolic
    assert DEFENSES["full_stack"].cryptographic_provenance
