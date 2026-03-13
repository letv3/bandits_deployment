from __future__ import annotations

from simulator.user_generator import User
from simulator.session_simulator import SessionState


def _bucket_pages_viewed(n: int) -> str:
    if n <= 4:
        return str(n)
    return "5plus"


def _bucket_cart_size(n: int) -> str:
    if n <= 2:
        return str(n)
    return "3plus"


class ContextBuilder:
    def build_shared_context(self, user: User, session_state: SessionState) -> str:
        pages = _bucket_pages_viewed(session_state.pages_viewed)
        cart = _bucket_cart_size(session_state.cart_size)
        page = session_state.current_page
        return (
            f"shared {user.vw_feature_str} "
            f"|session pages_viewed={pages} cart_size={cart} current_page={page}"
        )
