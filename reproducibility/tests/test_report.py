"""Guard the formal evaluation sample, its denominators, and the paired CV data."""
import gzip
import json
import math

import pytest

from report import check_record, metrics
from study import ROOT


def test_failed_fits_and_mcse():
    fits = [dict(cp=1, aw=.75), dict(cp=0, aw=.25),
            dict(cp=0, aw=None, failure='test')]
    result = metrics(fits, 'method')
    assert result['method_CP'] == 1/3
    assert math.isclose(result['method_CP_MCSE'], math.sqrt(2/27))
    assert result['method_AW'] == .5
    assert math.isclose(result['method_AW_MCSE'], .25)
    assert result['method_failures'] == 1


def test_validation_stream_and_changed_cv_choice_are_rejected():
    seen = set()
    with gzip.open(ROOT/'reference/replications.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            name = row['scenario']
            if name not in ('scalar', 'single') or name in seen:
                continue
            check_record(row)
            if name == 'scalar':
                row['stage'] = 2
                with pytest.raises(ValueError, match='stream'):
                    check_record(row)
            else:
                fit = row['comparator']
                fit['h_index'] = (fit['h_index'] + 1) % 7
                with pytest.raises(ValueError, match='CV'):
                    check_record(row)
            seen.add(name)
            if len(seen) == 2:
                break
    assert seen == {'scalar', 'single'}
