"""Core package marker.

Keep this module import-light so deterministic unit tests can run even when
optional GUI/CV dependencies are not installed in CI.
"""

__all__ = [
    "ActionController",
    "AIInterface",
    "GamePhase",
    "PlayedCardsTracker",
    "Recognizer",
    "StateMachine",
    "WindowManager",
]
