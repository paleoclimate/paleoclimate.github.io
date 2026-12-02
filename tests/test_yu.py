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


def _grid_csv(tmp_path, subtype='BWh'):
    path = tmp_path / 'grid.csv'
    path.write_text('LON,LAT,Land,Subtype\n-1.875,1.25,1,%s\n1.875,1.25,0,\n' % subtype, encoding='utf-8')
    return str(path)


def test_read_grid_names_the_file_on_a_bad_row(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('LON,LAT,Land,Subtype\nx,1.25,1,BWh\n', encoding='utf-8')
    with pytest.raises(ValueError, match='bad.csv'):
        yu.read_grid(str(path))


def test_unknown_land_subtype_is_reported(tmp_path, capsys):
    image, _plate = yu.grid_to_image(yu.read_grid(_grid_csv(tmp_path, subtype='Zz')))
    assert (image == 0).all()
    assert 'Zz' in capsys.readouterr().out


def test_compare_rejects_an_age_without_inputs(monkeypatch, capsys):
    import argparse
    monkeypatch.setattr(yu, 'present', lambda ages=yu.AGES: ['100'])
    with pytest.raises(SystemExit):
        yu.cmd_compare(argparse.Namespace(age='999'))
    assert '999' in capsys.readouterr().out


def test_cross_skips_ages_whose_fit_failed(monkeypatch, capsys):
    import argparse
    monkeypatch.setattr(yu.cb, 'images_present', lambda: ['100', '105'])
    monkeypatch.setattr(yu, 'present', lambda ages=yu.AGES: ['100', '105'])
    monkeypatch.setattr(yu.cb, 'fit_inputs', lambda ages: ages)
    monkeypatch.setattr(yu, 'fit_inputs', lambda ages: ages)
    failed = {a: RuntimeError('no fit') for a in ['100', '105']}
    monkeypatch.setattr(yu.cb, 'fit_ages', lambda inputs: failed)
    yu.cmd_cross(argparse.Namespace())
    out = capsys.readouterr().out
    assert '100 Ma' in out and 'skipped' in out
