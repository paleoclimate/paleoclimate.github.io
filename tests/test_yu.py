"""Yu et al. (2026) comparison: age pairing, subtype reduction, grid geometry.

Synthetic grids only; no project points, rasters or downloaded CSVs are read.
"""
import numpy as np
import pytest

import compare_yu as yu
from compare_floegel import DRY, SEMI, HUMID

YU_CRETACEOUS = [145, 142, 136, 131, 127, 122, 116, 111, 107, 103, 97, 92, 87, 81, 75, 69, 66]


def test_age_pairs_are_the_nearest_slice_with_ties_to_the_older():
    for age, paired in yu.AGE_PAIRS.items():
        assert yu.pair_age(age, YU_CRETACEOUS) == paired
    assert yu.pair_age('100', [97, 103]) == 103
    assert yu.pair_age('105', [103, 107]) == 107


def test_every_project_age_pairs_within_three_myr_and_once():
    assert all(abs(int(a) - y) <= 3 for a, y in yu.AGE_PAIRS.items())
    assert len(set(yu.AGE_PAIRS.values())) == len(yu.AGE_PAIRS)


@pytest.mark.parametrize('subtype, code', [
    ('BWh', DRY), ('BWk', DRY), ('BSh', SEMI), ('BSk', SEMI),
    ('AfAm', HUMID), ('AsAw', HUMID), ('Ca', HUMID), ('Db', HUMID), ('E', HUMID),
])
def test_subtypes_reduce_like_burgener(subtype, code):
    assert yu.SUBTYPE_CLASS[subtype] == code


def _grid(subtype_at, land_at):
    rows = []
    for lat in (2.5, 0.0, -2.5):
        for lon in (-3.75, 0.0, 3.75):
            rows.append((lon, lat, (lon, lat) in land_at, subtype_at.get((lon, lat), 'E')))
    return rows


def test_grid_image_is_north_up_and_ocean_is_zero():
    rows = _grid({(-3.75, 2.5): 'BWh', (3.75, -2.5): 'BSk'}, {(-3.75, 2.5), (3.75, -2.5)})
    image, plate = yu.grid_to_image(rows)
    n = yu.UPSAMPLE
    assert image.shape == (3 * n, 3 * n)
    assert image[0, 0] == DRY                  # north-west cell
    assert image[-1, -1] == SEMI               # south-east cell
    assert image[n + n // 2, n + n // 2] == 0  # ocean centre cell


def test_plate_puts_cell_centres_on_their_coordinates():
    rows = _grid({}, set())
    _image, plate = yu.grid_to_image(rows)
    n = yu.UPSAMPLE
    lon, lat = plate.to_lonlat(n + n / 2, n + n / 2)   # centre of the middle cell
    assert lon == pytest.approx(0.0)
    assert lat == pytest.approx(0.0)
    lon, lat = plate.to_lonlat(n / 2, n / 2)
    assert (lon, lat) == pytest.approx((-3.75, 2.5))


def test_sensitivity_moves_asaw_to_semiarid():
    rows = _grid({(0.0, 0.0): 'AsAw'}, {(0.0, 0.0)})
    image, _p = yu.grid_to_image(rows, yu.SENSITIVITY_OVERRIDES)
    centre = yu.UPSAMPLE + yu.UPSAMPLE // 2
    assert image[centre, centre] == SEMI
    image, _p = yu.grid_to_image(rows)
    assert image[centre, centre] == HUMID


def test_viewer_template_has_the_yu_slot():
    import render_map
    html = render_map.INDEX_TEMPLATE
    assert 'id="yuBtn"' in html
    assert 'setReportSlot(yuBtn, entry.yu)' in html
    assert '#yuBtn.is-absent' in html
    assert '>Comparison Yu et al. (2026)</button>' in html


def test_publish_runs_the_yu_comparison():
    import inspect
    import render_map
    assert "'compare_yu.py'" in inspect.getsource(render_map)
