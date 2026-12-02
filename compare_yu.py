"""
Spatial similarity between the Yu et al. (2026) paleo-Koppen grids and the
project class rasters.

Source: Yu, Lunt, Zhang, Hu & Wang (2026), The spatiotemporal distributions of
global paleo-Koppen climate zones during the Mesozoic-Cenozoic, Earth-Science
Reviews 279, 105543, doi:10.1016/j.earscirev.2026.105543. Data: Mendeley Data
doi:10.17632/wzmpm3njwf.1 (CC BY 4.0), one CSV per age,
``COMPARISON/inputs/yu2026/{age}Ma_climate_zone.csv``, unchanged.

Unlike Burgener, these are not figures but the classified HadCM3 grid itself
(3.75 x 2.5 degrees, cell centres in LON/LAT, ``Land`` mask, ``Subtype``). No
colour reading is needed. The palaeogeography is PALEOMAP, as in Burgener, so
the same shoreline fit (rotation plus shift, seeded by the other ages) lays the
Yu continents on our coastline.

Yu ages are about 5 Myr apart but not on our grid of ages. Each project age is
paired with the nearest Yu age; a tie goes to the older slice (AGE_PAIRS).

Subtype -> the project's three classes (same rule as Burgener, standard Koppen B):
  BWh, BWk                                  -> Dry (1)
  BSh, BSk                                  -> Semi-arid (2)
  AfAm, AsAw, Ca, Cb, Cc, Da, Db, Dc, E     -> Humid (3)
E (polar) is not arid in the paleo-Koppen scheme (B is tested by aridity
first), so it falls with the other non-arid zones. Ocean cells are ignored.
A sensitivity score also counts AsAw (seasonally dry tropics) as Semi-arid.

Usage:
  python compare_yu.py compare            # every paired age with a CSV
  python compare_yu.py compare --age 105
  python compare_yu.py cross              # Yu x Burgener, common ages
"""

import argparse
import csv
import os

import cv2
import numpy as np

import compare_burgener as cb
import compare_floegel as cf
from compare_floegel import DRY, SEMI, HUMID, CLASS_NAMES, CLASS_ORDER

ATLAS = 'yu'
YU_DIR = os.path.join(cf.INPUT_DIR, 'yu2026')
CELL_LON, CELL_LAT = 3.75, 2.5
UPSAMPLE = 15               # image pixels per grid cell; a thin shoreline for the fit

# Project age -> Yu et al. (2026) slice: nearest, ties to the older slice.
AGE_PAIRS = {
    '145': 145, '140': 142, '135': 136, '130': 131, '125': 127, '120': 122,
    '115': 116, '110': 111, '105': 107, '100': 103, '95': 97, '90': 92,
    '85': 87, '80': 81, '75': 75, '70': 69, '65': 66,
}
AGES = tuple(AGE_PAIRS)

SUBTYPE_CLASS = {
    'BWh': DRY, 'BWk': DRY,
    'BSh': SEMI, 'BSk': SEMI,
    'AfAm': HUMID, 'AsAw': HUMID, 'Ca': HUMID, 'Cb': HUMID, 'Cc': HUMID,
    'Da': HUMID, 'Db': HUMID, 'Dc': HUMID, 'E': HUMID,
}
SENSITIVITY_OVERRIDES = {'AsAw': SEMI}


def pair_age(age, yu_ages):
    """Nearest Yu age to a project age; a tie goes to the older slice."""
    target = int(age)
    return min(yu_ages, key=lambda yu: (abs(yu - target), -yu))


def csv_path(age):
    return os.path.join(YU_DIR, f'{AGE_PAIRS[age]}Ma_climate_zone.csv')


def summary_path():
    return os.path.join(cf.COMP_DIR, 'yu_summary.csv')


def read_grid(path: str) -> list[tuple[float, float, bool, str]]:
    """Rows of the Yu CSV as (lon, lat, land, subtype); a bad row names the file."""
    with open(path, newline='', encoding='utf-8') as handle:
        try:
            return [(float(r['LON']), float(r['LAT']), float(r['Land']) >= 0.5, r['Subtype'])
                    for r in csv.DictReader(handle)]
        except (KeyError, ValueError) as exc:
            raise ValueError(f'{os.path.basename(path)}: unreadable Yu grid row ({exc})') from exc


def grid_to_image(rows, overrides=None):
    """Class image of the grid (0 = ocean or unknown) and its PlateCarree.

    Cell centres sit on a regular 3.75 x 2.5 degree lattice. The image is
    north-up and each cell is UPSAMPLE x UPSAMPLE pixels, so the shoreline
    drawn from it is thin enough for the chamfer fit.
    """
    overrides = overrides or {}
    lons = sorted({r[0] for r in rows})
    lats = sorted({r[1] for r in rows}, reverse=True)
    col = {lon: i for i, lon in enumerate(lons)}
    row = {lat: i for i, lat in enumerate(lats)}
    cells = np.zeros((len(lats), len(lons)), dtype=np.uint8)
    unknown = set()
    for lon, lat, land, subtype in rows:
        if land:
            code = overrides.get(subtype, SUBTYPE_CLASS.get(subtype, 0))
            if not code:
                unknown.add(subtype)
            cells[row[lat], col[lon]] = code
    if unknown:
        # A new subtype would otherwise drop land cells without notice.
        print(f"[yu] unmapped land subtypes left out: {', '.join(sorted(unknown))}")
    image = np.kron(cells, np.ones((UPSAMPLE, UPSAMPLE), dtype=np.uint8))
    plate = cb.PlateCarree(0, 0, CELL_LON / UPSAMPLE, CELL_LAT / UPSAMPLE,
                           west=lons[0] - CELL_LON / 2, north=lats[0] + CELL_LAT / 2)
    return image, plate


def load(age, overrides=None):
    return grid_to_image(read_grid(csv_path(age)), overrides)


def present(ages=AGES):
    return [a for a in ages if os.path.isfile(csv_path(a)) and os.path.isfile(cf.geotiff_path(a))]


def fit_inputs(ages):
    inputs = {}
    for age in ages:
        image, plate = load(age)
        inputs[age] = (image > 0, plate, cf.geotiff_classes(age)[1])
    return inputs


def score(ref_classes, image, plate, meta, params=None):
    atlas_classes = cb.warp_to_raster(image, plate, meta, params).astype(np.int32)
    mask = atlas_classes > 0
    cm = cf.confusion_matrix(ref_classes, atlas_classes, mask)
    return atlas_classes, mask, cm, cf.compute_metrics(cm)


def _method_note(age, params, before, after):
    return (
        f"<b>Fonte:</b> Yu et al. (2026), Earth-Science Reviews 279, 105543; dados Mendeley "
        f"doi:10.17632/wzmpm3njwf.1 (CC BY 4.0), fatia de {AGE_PAIRS[age]} Ma pareada com "
        f"{age} Ma. <b>Metodo:</b> grade HadCM3 de 3,75 x 2,5 graus classificada em paleo-Koppen "
        "pelos autores; lida direto do CSV, sem leitura de cores. A paleogeografia (PALEOMAP) "
        "nao coincide com a nossa, entao a mesma rotacao e deslocamento ajustados pela costa do "
        f"Burgener alinham os continentes: rotacao {params[0]:+.2f} graus, deslocamento "
        f"{params[1]:+.2f} graus em longitude e {params[2]:+.2f} graus em latitude; distancia "
        f"media de costa {before:.2f} -> {after:.2f} graus. Compara-se so onde Yu tem terra. "
        "Classes: BW = Seco, BS = Semi-arido, demais (A, C, D, E) = Umido."
    )


def score_age(age, fit):
    if isinstance(fit, Exception):
        raise fit
    params, before, after = fit
    ref_classes, meta = cf.geotiff_classes(age)
    image, plate = load(age)
    atlas_classes, mask, cm, metrics = score(ref_classes, image, plate, meta, params)
    _c, _m, _cm, frame_metrics = score(ref_classes, image, plate, meta)
    sens_image, _p = load(age, SENSITIVITY_OVERRIDES)
    _c, _m, _cm, sensitivity_metrics = score(ref_classes, sens_image, plate, meta, params)

    ref_pct = cf.class_area_pct(ref_classes, mask)
    atlas_pct = cf.class_area_pct(atlas_classes, mask)
    shown = np.full(atlas_classes.shape + (3,), 255, np.uint8)
    for code in CLASS_ORDER:
        shown[atlas_classes == code] = cf.CLASS_RGB[code]
    cf.draw_coastline(shown, meta, age)
    cv2.imwrite(cf.warped_path(age, ATLAS), cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
    cf.save_metrics_csv(age, cm, metrics, ref_pct, atlas_pct, ATLAS)
    cf.save_class_composite(age, ref_classes, atlas_classes, mask, cm, ATLAS)
    cf.save_report_html(age, cm, metrics, ref_pct, atlas_pct, 'frame', 0, ATLAS,
                        method_note=_method_note(age, params, before, after),
                        extra_rows=cb._extra_rows(frame_metrics, sensitivity_metrics)
                        .replace('As/Aw', 'AsAw'))
    print(f"[yu] {age} Ma (Yu {AGE_PAIRS[age]} Ma) -> acuracia "
          f"{metrics.get('overall_accuracy', 0) * 100:.2f}% kappa {metrics.get('kappa', 0):.3f} "
          f"(sem ajuste {frame_metrics.get('kappa', 0):.3f}; "
          f"AsAw semi {sensitivity_metrics.get('kappa', 0):.3f})")
    return {
        'age_ma': age,
        'yu_age_ma': AGE_PAIRS[age],
        'accuracy_pct': round(metrics.get('overall_accuracy', 0) * 100, 2),
        'kappa': round(metrics.get('kappa', 0), 3),
        'accuracy_frame_only_pct': round(frame_metrics.get('overall_accuracy', 0) * 100, 2),
        'kappa_frame_only': round(frame_metrics.get('kappa', 0), 3),
        'kappa_asaw_semiarid': round(sensitivity_metrics.get('kappa', 0), 3),
        'rotation_deg': round(params[0], 2),
        'shift_lon_deg': round(params[1], 2),
        'shift_lat_deg': round(params[2], 2),
        'shore_distance_before_deg': round(before, 3),
        'shore_distance_after_deg': round(after, 3),
        'pixels': metrics.get('total_pixels', 0),
        **{f'area_pcvs_{CLASS_NAMES[c]}_pct': round(ref_pct[c], 2) for c in CLASS_ORDER},
        **{f'area_yu_{CLASS_NAMES[c]}_pct': round(atlas_pct[c], 2) for c in CLASS_ORDER},
    }


def cmd_compare(args):
    ages = present()
    if not ages:
        print(f'[yu] No Yu CSVs in {cf._rel(YU_DIR)}.')
        return
    if args.age and args.age not in ages:
        print(f'[yu] {args.age} Ma has no Yu CSV or GeoTIFF; available: {", ".join(ages)}')
        raise SystemExit(1)
    fits = cb.fit_ages(fit_inputs(ages))
    rows, failures = [], 0
    for age in ([args.age] if args.age else ages):
        try:
            rows.append(score_age(age, fits[age]))
        except Exception as exc:
            failures += 1
            print(f'[yu] {age} Ma failed: {exc}')
    if failures and not args.age:
        print(f'[yu] summary keeps {len(rows)} of {len(ages)} ages; see the failures above')
    if rows and not args.age:
        with open(summary_path(), 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f'[yu] summary -> {summary_path()}')
    if failures:
        raise SystemExit(1)


def cmd_cross(_args):
    """Yu x Burgener on the PCVS grid, over their common ages: do the references agree?"""
    ages = [a for a in cb.images_present() if a in AGE_PAIRS and a in present()]
    b_fits = cb.fit_ages(cb.fit_inputs(ages))
    y_fits = cb.fit_ages(fit_inputs(present()))
    rows = []
    for age in ages:
        failed = [f for f in (b_fits.get(age), y_fits.get(age)) if f is None or isinstance(f, Exception)]
        if failed:
            print(f'[yu] Yu x Burgener {age} Ma skipped: {failed[0] or "no fit"}')
            continue
        ref, meta = cf.geotiff_classes(age)
        rgb = cb.load_image(age)
        b_cls, b_mask, _cm, _m = cb.score(ref, rgb, cb.find_frame(rgb), meta, b_fits[age][0])
        image, plate = load(age)
        y_cls, y_mask, _cm, _m = score(ref, image, plate, meta, y_fits[age][0])
        both = b_mask & y_mask
        metrics = cf.compute_metrics(cf.confusion_matrix(b_cls, y_cls, both))
        rows.append({'age_ma': age, 'accuracy_pct': round(metrics.get('overall_accuracy', 0) * 100, 1),
                     'kappa': round(metrics.get('kappa', 0), 3), 'pixels': int(both.sum())})
        print(f"[yu] Yu x Burgener {age} Ma -> {rows[-1]['accuracy_pct']}% kappa {rows[-1]['kappa']}")
    if not rows:
        print('[yu] Yu x Burgener: no age could be scored; nothing written.')
        return
    path = os.path.join(cf.COMP_DIR, 'yu_x_burgener.csv')
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'[yu] cross -> {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Compara as grades paleo-Koppen de Yu et al. (2026) com os GeoTIFFs.')
    parser.add_argument('--suffix', default=cf.GEOTIFF_SUFFIX)
    sub = parser.add_subparsers(dest='command', required=True)
    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--age', choices=AGES)
    p_cmp.set_defaults(func=cmd_compare)
    sub.add_parser('cross', help='Yu x Burgener nas idades em comum').set_defaults(func=cmd_cross)
    args = parser.parse_args()
    cf.GEOTIFF_SUFFIX = args.suffix
    args.func(args)


if __name__ == '__main__':
    main()
