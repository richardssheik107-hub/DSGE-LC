"""#539. Disclosure projection of one already compared #538 group."""

from collections import Counter
from math import isfinite

from .record import ROOT, read, require


REG = ROOT / 'references/lc_evidence_delivery_history_counts_20261226.json'
PLAN = read(REG)
VARIANTS = ('point', 'client_and_production_rounding', 'plus_stock_display_tolerance')
CUSTODY = ('full', 'client', 'flexible')
QUANTITY_FIELDS = {
    'stock_status': 'prior_stock',
    'output_status': 'prior_output',
    'plan_status': 'inherited_plan',
    'quantity_status': 'joint_stock_output',
    'joint_status': 'joint_stock_output_plan',
    'with_current_status': 'joint_with_current_output',
}
COMPARISONS = ('compatible', 'ambiguous', 'contradicted')
RESOURCE_STATES = (*COMPARISONS, 'ineligible')
STOCKS = ('physical', 'flexible', 'earmarked', 'client', 'protected')
DIRECTIONS = ('down', 'flat', 'up')


def histogram(values, categories, *, missing=None):
    counts = Counter(values)
    require(set(counts) <= set(categories) | {missing}, 'Registered diagnostic dispositions only')
    present = sum(counts[k] for k in categories)
    return {
        'tested': present,
        **{k: counts[k] if present >= PLAN['minimum_support'] else None for k in categories},
    }


def quantity_counts(rows):
    require(all(set(row['variants']) == set(VARIANTS) and
                all(set(v) == set(CUSTODY) for v in row['variants'].values()) for row in rows),
            'Registered display precision and custody combinations')
    current = [row['current_output_status'] for row in rows]
    require(set(current) <= set(COMPARISONS), 'Current output status on each accepted opening')
    return {
        'current_output': histogram(current, COMPARISONS),
        'precision_and_custody': {
            variant: {
                custody: {
                    label: histogram(
                        (row['variants'][variant][custody][key] for row in rows),
                        COMPARISONS, missing='missing',
                    )
                    for key, label in QUANTITY_FIELDS.items()
                }
                for custody in CUSTODY
            }
            for variant in VARIANTS
        },
    }


def resource_counts(rows):
    actual = []
    for row in rows:
        status = row['status']
        require(row['id'] == 537 and row['branch'] == 'initial'
                and row['passed'] is (status == 'compatible')
                and row['false_exclusion'] is (status == 'contradicted'),
                'Consistent known-initial recovery disposition')
        actual.append(status)
    require(set(actual) <= {*RESOURCE_STATES, 'mismatch'}, 'Every accepted opening has a recovery disposition')
    return {
        'actual_initial_recovery': histogram(actual, (*RESOURCE_STATES, 'mismatch')),
        'initial_branch': histogram((row['initial_status'] for row in rows), RESOURCE_STATES),
        'alternative_union': histogram((row['union_status'] for row in rows), RESOURCE_STATES),
        'signed_history': histogram((row['history_status'] for row in rows), RESOURCE_STATES),
    }


def direction(value):
    require(type(value) in (int, float) and isfinite(value), 'Finite normalized stock diagnostic')
    threshold = PLAN['stock_direction_dead_band']
    return 'down' if value < -threshold else 'up' if value > threshold else 'flat'


def has_event(count, limit):
    require(type(count) is int and type(limit) is int and 0 <= count <= limit and limit > 0,
            'Valid corner and multiplier counts')
    return count > 0


def stock_counts(rows):
    targets = {}
    for month, row in rows:
        require(row['id'] == 536 and month == row['measured_month'] and
                not targets.keys() & row['targets'].keys(), 'Unique original stock openings and targets')
        targets.update(row['targets'])
    n = len(targets)
    require(n <= PLAN['maximum_targets'], 'Registered stock target population')
    corner_counts = {
        key: sum(has_event(row[field], row[limit]) for row in targets.values())
        for key, field, limit in (
            ('target_parent_with_corner', 'parent_corners', 'parent_nodes'),
            ('target_child_with_corner', 'corners', 'nodes'),
            ('target_child_with_positive_multiplier', 'positive_multipliers', 'nodes'),
        )
    }
    bridge = [row['measurement']['bridge_per_anchor_output'] for _, row in rows]
    return {
        'covered_targets': n,
        'corner_targets': {k: v if n >= PLAN['minimum_support'] else None for k, v in corner_counts.items()},
        'target_mean_change': {
            k: histogram((direction(row['change_per_anchor_output'][k]) for row in targets.values()), DIRECTIONS)
            for k in STOCKS
        },
        'fixed_cover_bridge': {
            key: histogram((direction(row[field]) for row in bridge), DIRECTIONS)
            for key, field in (('flexible', 'flexible_difference'), ('protected', 'protected_difference'))
        },
    }


def summary(a):
    """Project a single authenticated report.compare result without I/O or mutation.

    All leaves are nonnegative integer counts or None. Keep the result associated
    with its caller-supplied rule and denominator arm. The upstream comparison
    must already have authenticated the two privately held source editions.
    """
    require(a['id'] == PLAN['input'] and a['denom'] in ('ratio', 'level'),
            'One compared #538 normalization group')
    details = a['details']
    require(isinstance(details, dict) and len(details) <= PLAN['maximum_openings'],
            'Registered opening population')
    require(all(row['quantity']['month'] == month and
                all(row[key]['denom'] == a['denom'] for key in ('quantity', 'resources', 'stock'))
                for month, row in details.items()), 'One original opening and normalization per record')
    return {
        'covered_openings': len(details),
        'quantity': quantity_counts([row['quantity'] for row in details.values()]),
        'resources': resource_counts([row['resources'] for row in details.values()]),
        'stock': stock_counts([(month, row['stock']) for month, row in details.items()]),
    }
