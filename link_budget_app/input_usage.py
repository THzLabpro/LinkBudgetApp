"""Record distinct typical inputs read by one budget calculation, including rate trials."""
from contextlib import contextmanager
from contextvars import ContextVar


_current = ContextVar('budget_input_usage', default=None)


@contextmanager
def collect_typical_inputs(case):
    used = {}
    scopes = {'environment': '距离与环境', 'end0': case.ends[0].name, 'end1': case.ends[1].name,
              'direction0': 'A→B', 'direction1': 'B→A'}
    option_scopes = {(f'direction{i}', id(option.values)): f'{scopes[f"direction{i}"]} · 第 {j} 档'
                     for i, req in enumerate(case.directions) for j, option in enumerate(req.rate_options, 1)}
    token = _current.set((used, scopes, option_scopes))
    try:
        yield used
    finally:
        _current.reset(token)


def record_item(scope, key, item):
    current = _current.get()
    if current is not None and item is not None and item.value is not None and item.status == 'typical' and item.manual_override is not True:
        used, scopes, _ = current
        used[scopes.get(scope, scope), key] = item


def record_fields(scope, values, keys):
    current = _current.get()
    if current is not None:
        scope = current[2].get((scope, id(values)), scope)
        for key in keys:
            record_item(scope, key, values.get(key))
