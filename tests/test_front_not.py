from src.skills.predicates import ball_away_from_agent, front_not
from src.skills.state import ObjView, StateView


def test_front_not_ball():
    p = front_not("ball")
    assert p(StateView(front_type=None)) and p(StateView(front_type="key"))
    assert not p(StateView(front_type="ball"))
    assert p.spec == "front:not:ball"


def test_ball_away_from_agent():
    p = ball_away_from_agent(2)
    ball = lambda x, y: StateView(agent_pos=(3, 3), objects=(ObjView((x, y), "ball", "red"),))
    assert not p(ball(4, 4)) and not p(ball(3, 2))        # diagonal and orthogonal neighbours
    assert p(ball(5, 3)) and p(StateView(agent_pos=(3, 3)))   # two cells away; no ball at all
