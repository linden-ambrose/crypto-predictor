"""Pure admission check for the scoped high-resolution STANDARD host bridge."""
from collections.abc import Mapping

from crypto_predictor.routing_contracts import RouteBlocked


def require_standard_execution(route):
    """Return the same approved-route mapping only for effective STANDARD execution.

    This scoped check neither prepares a route nor grants execution permission.
    The caller must independently verify approvals, hashes and host authorization.
    """
    if not isinstance(route, Mapping) or route.get('effective_execution_tier') != 'standard':
        raise RouteBlocked('High-resolution host execution requires effective_execution_tier=standard')
    return route
