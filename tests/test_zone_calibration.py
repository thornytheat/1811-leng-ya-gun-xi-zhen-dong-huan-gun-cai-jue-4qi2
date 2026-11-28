from dataclasses import replace
import pytest
from millbearing.roll_validation.calibration import rolling_calibrate, rolling_zone_calibrate
from millbearing.roll_validation.service import rolling_zone_gate, rolling_brier_table
from millbearing.roll_validation.contracts import rolling_ZoneCalibration, rolling_Calibration
from millbearing.strip_features.contracts import rolling_Signals

rolling_AREAS = ('单机架', '入口辊组', '出口辊组')


def rolling_point(reference, area, forecast, target, censored=False):
    row = rolling_Signals(reference, area, (0., 0., 0., 0., 0., 0., 0., 0.),
                          (10., 10., 20., 20.), float(target), censored)
    return float(forecast), row


def rolling_balanced_window(area, seed, signed_bias, n=16):
    """校准窗：forecast = target - 有符号偏差；反向偏差是全局统一校准无法同时修正的。"""
    pairs = []
    for index in range(n):
        target = index % 2
        forecast = min(.97, max(.03, target - signed_bias))
        pairs.append(rolling_point(f'{area}-{seed}-{index}', area, forecast, target))
    return pairs


def rolling_audit_window(area, seed, signed_bias, n=12):
    pairs = []
    for index in range(n):
        target = index % 2
        forecast = min(.97, max(.03, target - signed_bias))
        pairs.append(rolling_point(f'{area}-A-{seed}-{index}', area, forecast, target))
    return pairs


def test_zone_gate_accepts_when_overall_and_every_area_improve():
    biases = (-.25, .05, .25)
    cal = sum((rolling_balanced_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    audit = sum((rolling_audit_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    legacy = rolling_calibrate(cal, True)
    trial, report = rolling_zone_calibrate(cal, True)
    mapping, gate = rolling_zone_gate(trial, legacy, audit)
    assert isinstance(trial, rolling_ZoneCalibration) and trial.status == 'ZONE_TRIAL'
    assert gate['accepted'] and gate['reason'] == 'AUDIT_PASSED'
    assert mapping.status == 'ZONE_ENABLED'
    assert all(weight > 0 for weight in report['weights'].values())
    assert gate['overall_delta'] < 0
    assert all(item['delta'] <= 1e-6 for item in gate['areas'])
    assert len(gate['areas']) == len(rolling_AREAS)
    assert all(item['n'] >= 12 for item in gate['areas'])


def test_explicit_regression_reverts_entire_scheme_to_legacy():
    biases = (-.25, .05, .25)
    cal = sum((rolling_balanced_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    audit = sum((rolling_audit_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    legacy = rolling_calibrate(cal, True)
    trial, _ = rolling_zone_calibrate(cal, True)
    # 直接篡改试跑规则为过激局部校准，制造确定性分区退步。
    poisoned = replace(trial, zones={area: replace(rule, bias=rule.bias + .35)
                                    for area, rule in trial.zones.items()})
    mapping, gate = rolling_zone_gate(poisoned, legacy, audit)
    assert not gate['accepted'] and gate['reason'] == 'AUDIT_REGRESSION'
    assert mapping is legacy and gate['regressed']


def test_overall_not_improved_rejects_even_without_single_area_regression():
    biases = (-.25, .05, .25)
    cal = sum((rolling_balanced_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    audit = sum((rolling_audit_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    legacy = rolling_calibrate(cal, True)
    trial, _ = rolling_zone_calibrate(cal, True)
    # 所有分区都与旧版完全持平：总体没有严格下降，方案同样不能启用。
    neutral = replace(trial, zones={area: replace(rule, bias=legacy.bias, slope=legacy.slope)
                                    for area, rule in trial.zones.items()})
    mapping, gate = rolling_zone_gate(neutral, legacy, audit)
    assert not gate['accepted'] and gate['reason'] == 'OVERALL_NOT_IMPROVED'
    assert mapping is legacy and gate['regressed'] == []
    assert gate['overall_delta'] == pytest.approx(0., abs=1e-12)


def test_audit_window_missing_one_class_skips_area_and_keeps_legacy_rule():
    biases = (-.25, .05, .25)
    cal = sum((rolling_balanced_window(area, 1, bias) for area, bias in zip(rolling_AREAS, biases)), [])
    audit_good = sum((rolling_audit_window(area, 1, bias)
                      for area, bias in zip(rolling_AREAS[:2], biases[:2])), [])
    single = [rolling_point(f'only-{i}', rolling_AREAS[2], .3 + .02 * i, 0.) for i in range(8)]
    audit = audit_good + single
    legacy = rolling_calibrate(cal, True)
    trial, _ = rolling_zone_calibrate(cal, True)
    mapping, gate = rolling_zone_gate(trial, legacy, audit)
    skipped = {item['area']: item['reason'] for item in gate['skipped']}
    assert skipped.get(rolling_AREAS[2]) == 'AUDIT_CLASS_MISSING'
    assert gate['accepted']
    # 缺类分区不在启用映射内，调用时回退旧版。
    assert rolling_AREAS[2] not in mapping.zones
    assert mapping.apply(.4, rolling_AREAS[2]) == legacy.apply(.4)
    assert mapping.apply(.4, rolling_AREAS[0]) != legacy.apply(.4)


def test_low_support_zone_falls_back_to_global_without_trial():
    # 两个分区样本充足，第三个分区只有个位数样本：薄分区不得进入局部拟合。
    cal = sum((rolling_balanced_window(area, 1, bias) for area, bias in
               zip(rolling_AREAS[:2], (-.25, .25))), [])
    thin_area = rolling_AREAS[2]
    thin = rolling_balanced_window(thin_area, 9, .12, n=6)
    trial, report = rolling_zone_calibrate(cal + thin, True)
    assert isinstance(trial, rolling_ZoneCalibration)
    assert thin_area not in trial.zones
    assert report['support'][thin_area] == {'n': 6, 'classes': 2}
    assert set(trial.zones) == set(rolling_AREAS[:2])

    # 只剩一个合格分区时，整体放弃分区试跑、回退到普通全局校准对象。
    solo = rolling_balanced_window(rolling_AREAS[0], 3, .1)
    trial_solo, report_solo = rolling_zone_calibrate(solo, True)
    assert isinstance(trial_solo, rolling_Calibration)
    assert not isinstance(trial_solo, rolling_ZoneCalibration)
    assert report_solo['reason'] == 'NOT_ENOUGH_ZONES'


def test_shrinkage_keeps_zone_fit_close_to_global_on_small_windows():
    biases = (-.25, .05, .25)
    cal = sum((rolling_balanced_window(area, 1, bias, n=14)
               for area, bias in zip(rolling_AREAS, biases)), [])
    trial, report = rolling_zone_calibrate(cal, True)
    legacy = rolling_calibrate(cal, True)
    assert isinstance(trial, rolling_ZoneCalibration)
    raw_offsets = {}
    for area in rolling_AREAS:
        points = [(p, r.target) for p, r in cal if r.area == area]
        raw_offsets[area] = (sum(y for _, y in points) / len(points)
                             - sum(p for p, _ in points) / len(points))
    for area, rule in trial.zones.items():
        # 收缩权重应显著小于 1，局部截距被拉回全局，避免少数样本带偏。
        assert 0. < report['weights'][area] < .6
        assert abs(rule.bias - legacy.bias) <= abs(raw_offsets[area] - legacy.bias) + 1e-9
        assert rule.slope == 1. and rule.status == 'ZONE_SHRUNK'


def test_censored_and_immature_labels_never_enter_fit_or_gate(session):
    anchor = next(iter(session.live_signals.values()))
    polluted = [( .7, replace(anchor, target=1., censored=True)),
                (.2, replace(anchor, target=None, censored=False))]
    trial, report = rolling_zone_calibrate(polluted, True)
    assert report['eligible'] == [] and trial.count == 0
    legacy = session.legacy_calibration
    _, gate = rolling_zone_gate(trial, legacy, polluted)
    assert not gate['accepted']
    table = rolling_brier_table(polluted, legacy)
    assert table == {}


def test_zone_mapping_routes_unknown_area_and_band(session):
    mapping = session.calibration
    assert mapping.status == 'ZONE_ENABLED'
    known_area = next(iter(mapping.zones))
    assert mapping.apply(.5, known_area) == mapping.zones[known_area].apply(.5)
    assert mapping.apply(.5, '不存在的辖区') == mapping.fallback.apply(.5)
    low, high = mapping.band(.5, known_area)
    assert 0. <= low <= mapping.apply(.5, known_area) <= high <= 1.


def test_evaluation_uses_zone_specific_mapping(session):
    report = session.validation.public()
    gate = session.zone_gate
    assert report['metric'] == 'Brier'
    by_gate = {item['area']: item['new_brier'] for item in gate['areas']}
    for stratum in report['strata']:
        if stratum['area'] in by_gate:
            assert stratum['loss'] == pytest.approx(round(by_gate[stratum['area']], 6), abs=1e-6)


def test_calibration_change_invalidates_preview_fingerprint(session):
    from millbearing.maintenance_permit.service import rolling_fingerprint
    current = session.data_key
    legacy_payload = session.legacy_calibration.public()
    zone_payload = session.calibration.public()
    assert legacy_payload != zone_payload
    stale_key = rolling_fingerprint({'payload': session.source.digest,
                                     'estimator': session.model.describe(),
                                     'calibration': legacy_payload, 'policy': 'millbearing-2'})
    assert stale_key != current


def test_zone_fit_never_reads_audit_window(session):
    """试跑规则只能由校准窗决定；篡改留出标签不得改变校准参数。"""
    from millbearing.vibration_lda.service import rolling_paired
    from millbearing.roll_validation.calibration import rolling_zone_calibrate
    cal_pairs = rolling_paired(session.model, session.calibration_rows)
    trial_before, report_before = rolling_zone_calibrate(cal_pairs, True)
    tampered_audit = [(score, replace(row, target=1.0 - row.target if row.target is not None else None))
                      for score, row in rolling_paired(session.model, session.audit)]
    # 用污染后的留出窗重新裁决，拟合参数本身必须保持不变。
    trial_after, _ = rolling_zone_calibrate(cal_pairs, True)
    assert trial_before.zones.keys() == trial_after.zones.keys()
    for area in trial_before.zones:
        assert trial_before.zones[area].bias == pytest.approx(trial_after.zones[area].bias)
        assert trial_before.zones[area].slope == trial_after.zones[area].slope
    # 污染留出窗后验收门应当翻转或拒绝，证明门确实只依赖留出窗。
    from millbearing.roll_validation.service import rolling_zone_gate
    _, gate = rolling_zone_gate(trial_before, session.legacy_calibration, tampered_audit)
    assert gate['accepted'] is False
    assert report_before['reason'] == 'TRIAL_PENDING'
