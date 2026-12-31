class _Any:   # the test file is only read for its model builder
    def __getattr__(self, n): return self
    def __call__(self, *a, **k): return a[0] if len(a) == 1 and callable(a[0]) and not k else self
import sys; sys.modules.setdefault("pytest", _Any())
