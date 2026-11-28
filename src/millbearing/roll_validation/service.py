from collections import defaultdict
from statistics import mean, median
from .calibration import rolling_calibrate, rolling_residual_radius
from .contracts import rolling_Calibration, rolling_Validation, rolling_ZoneCalibration


# 留出窗 Brier 的浮点与抽样噪声容忍：退步不超过该值视为持平，可启用；总体必须严格下降。
rolling_GATE_TOLERANCE = 1e-6


def rolling_benchmark(labels, classification):
    rolling_settled = [rolling_label for rolling_label in labels if rolling_label is not None]
    if not rolling_settled:
        raise ValueError('参考线缺少成熟结果')
    return mean(rolling_settled) if classification else median(rolling_settled)


def rolling_average_precision(points):
    rolling_total = sum(rolling_actual == 1 for _, rolling_actual in points)
    if not rolling_total:
        return None
    rolling_buckets = defaultdict(list)
    for rolling_estimate, rolling_actual in points:
        rolling_buckets[rolling_estimate].append(rolling_actual)
    rolling_considered = rolling_retrieved = 0
    rolling_result = 0.0
    for rolling_score in sorted(rolling_buckets, reverse=True):
        rolling_group = rolling_buckets[rolling_score]
        rolling_hits = int(sum(rolling_group))
        rolling_retrieved += rolling_hits
        rolling_considered += len(rolling_group)
        rolling_result += rolling_hits / rolling_total * rolling_retrieved / rolling_considered
    return rolling_result


def rolling_evaluate(pairs, mapping, baseline, classification):
    rolling_by_area = defaultdict(list)
    for raw, row in pairs:
        if row.target is None or row.censored:
            continue
        rolling_estimate = mapping.apply(raw, row.area)
        low, high = mapping.band(raw, row.area)
        rolling_by_area[row.area].append((rolling_estimate, row.target, low <= row.target <= high))
    rows = [rolling_record for rolling_group in rolling_by_area.values() for rolling_record in rolling_group]
    rolling_loss = lambda guess, rolling_actual: (guess-rolling_actual)**2 if classification else abs(guess-rolling_actual)
    rolling_strata = tuple({'area': area, 'n': len(records), 'loss': round(mean(rolling_loss(e, y) for e, y, _ in records), 6),
                    'covered': sum(rolling_covered for _, _, rolling_covered in records)} for area, records in sorted(rolling_by_area.items()))
    return rolling_Validation('Brier' if classification else 'MAE',
                      mean(rolling_loss(rolling_estimate, rolling_actual) for rolling_estimate, rolling_actual, _ in rows) if rows else None,
                      mean(rolling_loss(baseline, rolling_actual) for _, rolling_actual, _ in rows) if rows else None,
                      len(rows), sum(y == 1 for _, y, _ in rows) if classification else 0,
                      sum(rolling_overlap for _, _, rolling_overlap in rows),
                      rolling_average_precision([(e,y) for e,y,_ in rows]) if classification else None, rolling_strata)


def rolling_brier_table(pairs, mapping):
    """只统计成熟且未截尾样本，按分区返回 (n, 正例数, Brier)。"""
    rolling_table = {}
    for raw, row in pairs:
        if row.target is None or row.censored:
            continue
        rolling_table.setdefault(row.area, []).append((mapping.apply(raw, row.area), row.target))
    return {area: {'n': len(records), 'positive': sum(y == 1 for _, y in records),
                   'brier': mean((estimate-target)**2 for estimate, target in records)}
            for area, records in rolling_table.items()}


def rolling_zone_gate(trial, legacy, audit_pairs):
    """留出窗验收：总体 Brier 必须严格下降，且每个两类齐全的分区不得退步。

    迟到样本和未成熟标签已在时间窗阶段剔除，不进入本评估。留出窗缺少任一类
    结果的分区不参与裁决并沿用旧版；验收不通过则全部分区沿用旧版。
    """
    if not isinstance(trial, rolling_ZoneCalibration):
        return legacy, {'accepted': False, 'reason': 'NOT_A_ZONE_TRIAL', 'areas': [], 'weights': {}}
    rolling_new = rolling_brier_table(audit_pairs, trial)
    rolling_old = rolling_brier_table(audit_pairs, legacy)
    rolling_areas, rolling_skips = [], []
    for area, record in sorted(rolling_new.items()):
        if record['n'] == 0 or record['positive'] in (0, record['n']) or area not in rolling_old:
            rolling_skips.append({'area': area, 'reason': 'AUDIT_CLASS_MISSING', **record})
            continue
        rolling_areas.append({'area': area, 'n': record['n'], 'positive': record['positive'],
                      'new_brier': record['brier'], 'old_brier': rolling_old[area]['brier'],
                      'delta': record['brier'] - rolling_old[area]['brier']})
    if not rolling_areas:
        return legacy, {**trial.gate, 'accepted': False, 'reason': 'NO_AUDITABLE_AREA',
                        'areas': rolling_areas, 'skipped': rolling_skips}
    rolling_new_overall = mean(record['new_brier'] for record in rolling_areas)
    rolling_old_overall = mean(record['old_brier'] for record in rolling_areas)
    rolling_regressed = [record['area'] for record in rolling_areas
                         if record['delta'] > rolling_GATE_TOLERANCE]
    rolling_accepted = (rolling_new_overall < rolling_old_overall) and not rolling_regressed
    if rolling_accepted:
        rolling_kept = dict(trial.zones)
        for record in rolling_skips:
            rolling_kept.pop(record['area'], None)
        gate = {**trial.gate, 'accepted': True, 'reason': 'AUDIT_PASSED',
                'overall_new': rolling_new_overall, 'overall_old': rolling_old_overall,
                'overall_delta': rolling_new_overall - rolling_old_overall,
                'areas': rolling_areas, 'skipped': rolling_skips, 'regressed': []}
        return rolling_ZoneCalibration(rolling_kept, legacy, 'ZONE_ENABLED', True, gate), gate
    gate = {**trial.gate, 'accepted': False,
            'reason': 'AUDIT_REGRESSION' if rolling_regressed else 'OVERALL_NOT_IMPROVED',
            'overall_new': rolling_new_overall, 'overall_old': rolling_old_overall,
            'overall_delta': rolling_new_overall - rolling_old_overall,
            'areas': rolling_areas, 'skipped': rolling_skips, 'regressed': rolling_regressed}
    return legacy, gate


def rolling_audit_residuals(pairs,calibration):
    from statistics import median
    residuals = [(calibration.apply(rolling_score,row.area)-row.target,row.area) for rolling_score,row in pairs
                 if row.target is not None and not row.censored]
    if not residuals:
        return {'median':None,'bias':None,'coverage':None,'bands':[]}
    rolling_buckets = []
    for area in sorted({name for _,name in residuals}):
        rolling_signed = [rolling_error for rolling_error,name in residuals if name==area]
        rolling_rule = calibration.zones.get(area, calibration.fallback) if isinstance(calibration, rolling_ZoneCalibration) else calibration
        rolling_inside = sum(abs(rolling_error)<=rolling_rule.radius+1e-12 for rolling_error in rolling_signed)
        rolling_buckets.append({'area':area,'observed':len(rolling_signed),'bias':mean(rolling_signed),
                        'covered':rolling_inside,'overestimate':sum(rolling_error>0 for rolling_error in rolling_signed),
                        'underestimate':sum(rolling_error<0 for rolling_error in rolling_signed)})
    rolling_global_error = [rolling_error for rolling_error,_ in residuals]
    return {'median':median(rolling_global_error),'bias':mean(rolling_global_error),'bands':rolling_buckets,
            'coverage':sum(row['covered'] for row in rolling_buckets)/len(rolling_global_error)}


def rolling_reliability_points(pairs,mapping):
    rolling_effective = [(mapping.apply(rolling_score,row.area),row.target) for rolling_score,row in pairs if row.target is not None and not row.censored]
    if not mapping.classification:
        return []
    rolling_bins = [[] for _ in range(5)]
    for rolling_projection,rolling_actual in rolling_effective:
        rolling_bins[min(4,int(rolling_projection*5))].append((rolling_projection,rolling_actual))
    rolling_reliability = []
    for rolling_index,points in enumerate(rolling_bins):
        if points:
            rolling_avg_pred = mean(prediction for prediction,_ in points)
            rolling_rate = mean(rolling_actual for _,rolling_actual in points)
        else:
            rolling_avg_pred = rolling_rate = None
        rolling_reliability.append({'bin':rolling_index,'bounds':[rolling_index/5,(rolling_index+1)/5],'n':len(points),
                            'predicted':rolling_avg_pred,'observed':rolling_rate,
                            'gap':abs(rolling_avg_pred-rolling_rate) if points else None})
    return rolling_reliability
def rolling_choose_operating_threshold(pairs,mapping,missed_cost=3.,false_cost=1.):
    if min(missed_cost,false_cost)<=0:
        raise ValueError('复核成本须为正')
    if not mapping.classification:
        return None
    labels = [(mapping.apply(rolling_score,rolling_point.area),rolling_point.target) for rolling_score,rolling_point in pairs if not rolling_point.censored and rolling_point.target is not None]
    if len({rolling_label for _,rolling_label in labels})<2:
        return None
    rolling_cases = []
    for rolling_level in (.15,.25,.35,.45,.55,.65,.75,.85):
        rolling_missed = sum(rolling_score<rolling_level and rolling_observed==1 for rolling_score,rolling_observed in labels)
        rolling_unnecessary = sum(rolling_score>=rolling_level and rolling_observed==0 for rolling_score,rolling_observed in labels)
        rolling_cases.append({'threshold':rolling_level,'missed':rolling_missed,'unnecessary':rolling_unnecessary,
                      'dispatch_loss':missed_cost*rolling_missed+false_cost*rolling_unnecessary})
    return {'minimum':min(rolling_cases,key=lambda rolling_item:(rolling_item['dispatch_loss'],rolling_item['missed'],rolling_item['threshold'])),'grid':rolling_cases}
