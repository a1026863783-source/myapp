import sys
import json
sys.path.append('D:\\myapp')
from core.recognizer import Recognizer
cfg = json.load(open('D:\\myapp\\config.json', encoding='utf-8'))
r = Recognizer(window_manager=None, config=cfg)
print('match:', getattr(r, 'match_threshold', None))
print('played:', getattr(r, 'played_card_match_threshold', None))
print('bottom:', getattr(r, 'bottom_card_match_threshold', None))
print('landlord:', getattr(r, 'landlord_badge_match_threshold', None))
print('top_cards_fallback:', getattr(r, 'top_cards_template_fallback_threshold', None))
