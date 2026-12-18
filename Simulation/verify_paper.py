"""Check the generated results against the values reported in the paper."""
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
PAPER_FIGURES = HERE / 'paper'


def load(name):
    return json.loads((RESULTS / name).read_text(encoding='utf8'))


def close(a, b, tol=1e-10):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def check(ok, name, detail):
    print(('PASS' if ok else 'FAIL') + '  ' + name + ': ' + str(detail))
    return bool(ok)


def main():
    s = load('summary.json')
    primary, periodic, nonlinear = s['primary'], s['periodic'], s['nonlinear']
    checks = []

    checks.append(check(
        (periodic['events'], periodic['transactions']) == (11994, 18000),
        'Table II: periodic events/refreshes', (periodic['events'], periodic['transactions'])))
    checks.append(check(
        (primary['events'], primary['transactions']) == (232, 711),
        'Table II: triggered quadratic events/refreshes', (primary['events'], primary['transactions'])))
    checks.append(check(
        (nonlinear['events'], nonlinear['transactions']) == (249, 791),
        'Table II: triggered nonlinear events/refreshes', (nonlinear['events'], nonlinear['transactions'])))

    errors = (format(periodic['end_error'], '.2e'),
              format(primary['end_error'], '.2e'),
              format(nonlinear['end_error'], '.2e'))
    checks.append(check(errors == ('1.44e-05', '1.29e-05', '1.64e-05'),
                        'Table II: rounded final errors', errors))

    ex = {(e['observer'], e['target']): e for e in s['examples']}
    e2, e4, e45 = ex[('1', 2)], ex[('1', 4)], ex[('1,5', 4)]
    checks.append(check(
        round(e2['b_min'], 5) == -1.22614 and round(e2['b_max'], 5) == 9.80291,
        'Section VI-B: b2 interval for observer 1', (round(e2['b_min'], 5), round(e2['b_max'], 5))))
    checks.append(check(
        round(e2['b_true'], 5) == 7.32352 and round(e2['radius'], 5) == 5.51452,
        'Section VI-B: b2 center and radius', (round(e2['b_true'], 5), round(e2['radius'], 5))))
    checks.append(check(
        round(e4['radius'], 4) == 3.6408 and abs(e45['radius']) < 1e-12,
        'Section VI-B: b4 radius with observer 1 and with observers 1,5',
        (round(e4['radius'], 4), round(e45['radius'], 12))))
    checks.append(check(
        all(t['max_dx'] < 4.45e-16 for t in s['alternative_inputs']) and
        all(t['identical_events'] and t['identical_integer_log'] for t in s['alternative_inputs']),
        'Section VI-B: replay state difference and event/log equality',
        [t['max_dx'] for t in s['alternative_inputs']]))
    checks.append(check(s['privacy_cases'] == 450, 'Section VI-B: privacy cases', s['privacy_cases']))
    checks.append(check(s['pair_zero_U8'] == 1, 'Section VI-B: pair singleton count at U=8', s['pair_zero_U8']))

    checks.append(check(s['direct_equal'] is True, 'Section VI-E: SingleMod/direct equality', s['direct_equal']))
    checks.append(check(primary['P'] == 2 ** 38 - 1 and primary['modulus_bits'] == 38,
                        'Section VI-E: modulus', (primary['P'], primary['modulus_bits'])))
    checks.append(check(primary['max_abs_Y'] == 3362969158,
                        'Section VI-E: largest |Y|', primary['max_abs_Y']))
    checks.append(check(round(primary['eta_beta'], 4) == 0.7721,
                        'Section VI-E: eta*beta', round(primary['eta_beta'], 4)))
    checks.append(check(primary['drift'] < 1e-9, 'Section VI-E: gradient-sum drift', primary['drift']))
    checks.append(check(round(s['certificate']['asymptotic_euclidean_bound'], 5) == 0.00554,
                        'Section VI-E: asymptotic bound',
                        s['certificate']['asymptotic_euclidean_bound']))
    checks.append(check(s['max_public_cut_delta'] < 1e-14 and s['max_cut_LP_delta'] < 1e-14,
                        'Section VI-B: cut/LP agreement',
                        (s['max_public_cut_delta'], s['max_cut_LP_delta'])))

    g = load('grid.json')
    checks.append(check(g['count'] == 320001, 'Section VI-C: grid count', g['count']))
    checks.append(check(g['metrics']['events'] == 262 and g['metrics']['transactions'] == 812,
                        'Section VI-C: grid events/updates',
                        (g['metrics']['events'], g['metrics']['transactions'])))
    checks.append(check(all(g[k] for k in ('bitwise_state_match', 'integer_messages_match', 'trigger_match')),
                        'Section VI-C: grid replay flags',
                        {k: g[k] for k in ('bitwise_state_match', 'integer_messages_match', 'trigger_match')}))

    cap = load('capacity_design.json')
    checks.append(check(round(cap[1]['U'], 3) == 6.592 and
                        abs(cap[1]['min_radius'] - 3.0) < 1e-9 and
                        cap[0]['min_radius'] < 3.0 < cap[2]['min_radius'],
                        'Section VI-B: U_min and three-point check',
                        (round(cap[1]['U'], 3), cap[1]['min_radius'])))

    expected = {
        'base': ('None', 2, 0.0, 5.763, 711),
        '1-5': ('1,5', 2, 0.0, 6.494, 756),
        '2-3': ('2,3', 2, 0.0, 6.355, 795),
        '2-4': ('2,4', 3, 1.672, 6.429, 754),
        '3-4': ('3,4', 3, 1.672, 6.494, 831),
        '4-6': ('4,6', 3, 2.440, 6.494, 709),
        '5-6': ('5,6', 2, 0.0, 6.494, 736),
    }
    with (RESULTS / 'link_summary.csv').open(newline='', encoding='utf8') as f:
        rows = {r['link']: r for r in csv.DictReader(f)}
    ok = True
    detail = []
    for key, (label, degree, minimum, median, refreshes) in expected.items():
        r = rows[key]
        row_ok = (int(r['min_degree']) == degree and
                  round(float(r['minimum']), 3) == minimum and
                  round(float(r['median']), 3) == median and
                  int(r['refreshes']) == refreshes)
        ok = ok and row_ok
        detail.append((label, row_ok))
    checks.append(check(ok, 'Table I: link degrees, minima, medians, refreshes', detail))

    for name in ('intervals.png', 'trajectory.png'):
        p = RESULTS / name
        checks.append(check(p.is_file() and p.stat().st_size > 0, 'Reference figure image: ' + name, str(p)))
    for name in ('intervals.pdf', 'trajectory.pdf'):
        p = PAPER_FIGURES / name
        if p.is_file():
            print('INFO  generated figure: ' + str(p))
        else:
            print('INFO  figure not yet generated: ' + str(p) + ' (run python run.py first)')

    passed = sum(1 for x in checks if x)
    print('SUMMARY: %d/%d checks passed' % (passed, len(checks)))
    if passed != len(checks):
        sys.exit(1)
    print('Compare Simulation/paper/intervals.pdf and trajectory.pdf with the manuscript figures.')
    print('The mathematical checks above cover the values reported in the text and tables.')


if __name__ == '__main__':
    main()
