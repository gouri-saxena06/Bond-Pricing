import decimal

import pytest


@pytest.fixture(autouse=True)
def _engine_precision():
    """Test-side Decimal arithmetic uses the same 50-digit context as the engine, so identities hold."""
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        yield
