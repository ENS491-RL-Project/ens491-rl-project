from src.skills.predicates import front_not
from src.skills.state import StateView


def test_front_not_ball():
    p = front_not("ball")
    assert p(StateView(front_type=None)) and p(StateView(front_type="key"))
    assert not p(StateView(front_type="ball"))
    assert p.spec == "front:not:ball"
