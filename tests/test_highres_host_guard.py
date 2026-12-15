"""No live routing, permissions or host execution in scoped admission tests."""
import copy

import pytest

from crypto_predictor.routing_contracts import RouteBlocked
from scripts.highres_host_guard import require_standard_execution


def test_standard_accepts_same_route_without_mutation():
    route={'effective_execution_tier':'standard','model':'gpt-6.1-sol','extra':{'approved':True}}
    before=copy.deepcopy(route)
    assert require_standard_execution(route) is route
    assert route==before


@pytest.mark.parametrize('route',[
    {'effective_execution_tier':'advanced'},
    {'effective_execution_tier':'economical'},
    {'effective_execution_tier':'STANDARD'},
    {'effective_execution_tier':None},
    {'effective_execution_tier':True},
    {'effective_execution_tier':['standard']},
    {'tier':'standard'},
    {},None,[], 'standard', 42,
])
def test_nonstandard_or_malformed_rejects_without_mutation(route):
    before=copy.deepcopy(route)
    with pytest.raises(RouteBlocked,match='requires effective_execution_tier=standard'):
        require_standard_execution(route)
    assert route==before
