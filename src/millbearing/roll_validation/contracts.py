from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class rolling_Calibration:
    bias: float
    slope: float
    radius: float
    count: int
    status: str
    classification: bool

    def apply(self, forecast, area=None):
        value = self.bias + self.slope * forecast
        return max(0., min(1., value)) if self.classification else max(0., value)

    def band(self, forecast, area=None):
        adjusted = self.apply(forecast, area)
        low = max(0., adjusted - self.radius)
        high = min(1., adjusted + self.radius) if self.classification else adjusted + self.radius
        return low, high

    def public(self):
        return dict(offset=self.bias, scale=self.slope, residual_width=self.radius,
                    samples=self.count, status=self.status)

@dataclass(frozen=True, slots=True)
class rolling_ZoneCalibration:
    """分区复合校准器：每个分区一条收缩后的局部规则，缺位时回退全局旧版。"""
    zones: dict
    fallback: rolling_Calibration
    status: str
    classification: bool
    gate: dict

    def _rule(self, area):
        return self.zones.get(area, self.fallback)

    def apply(self, forecast, area=None):
        mapping = self.fallback if area is None else self._rule(area)
        return mapping.apply(forecast)

    def band(self, forecast, area=None):
        mapping = self.fallback if area is None else self._rule(area)
        return mapping.band(forecast)

    @property
    def radius(self):
        return self.fallback.radius

    @property
    def count(self):
        return sum(rule.count for rule in self.zones.values())

    def public(self):
        return {'mode': 'zone' if self.status == 'ZONE_ENABLED' else 'global',
                'status': self.status, 'samples': self.count,
                'offset': self.fallback.bias, 'scale': self.fallback.slope,
                'residual_width': self.fallback.radius,
                'zones': [{'area': area, **rule.public(), 'shrink_weight': self.gate['weights'].get(area, 0.)}
                          for area, rule in sorted(self.zones.items())],
                'gate': self.gate}

@dataclass(frozen=True, slots=True)
class rolling_Validation:
    metric: str
    model: float | None
    baseline: float | None
    count: int
    positive: int
    covered: int
    average_precision: float | None
    strata: tuple[dict, ...]

    def public(self):
        return {'metric': self.metric, 'model': self.model, 'baseline': self.baseline,
                'count': self.count, 'positives': self.positive, 'covered': self.covered,
                'average_precision': self.average_precision, 'strata': list(self.strata)}
