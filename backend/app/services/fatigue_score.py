"""Edge implementation of the agreed live fatigue scoring rules."""
import math
from datetime import datetime, timezone


def score_at(state, now=None):
    score = float(state.get('score') or 0)
    if state.get('state') == 'awake' and state.get('state_since'):
        try:
            since = datetime.fromisoformat(str(state['state_since']).replace('Z','+00:00'))
            since = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
            current = datetime.now(timezone.utc).timestamp() if now is None else now
            score -= max(0,math.floor((current-since.timestamp())/30))*5
        except (ValueError,TypeError):
            pass
    return round(min(100,max(0,score)),2)


def risk_level(score):
    return 'low' if score <= 25 else 'moderate' if score <= 40 else 'high'


def transition_score(previous, state, at):
    score = score_at(previous, at.timestamp()) if previous else 0
    return min(100, score + 12) if state == 'fatigued' else score
