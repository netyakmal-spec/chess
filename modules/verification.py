from __future__ import annotations

import chess


def same_position(actual: chess.Board, expected: chess.Board) -> bool:
    return actual.piece_map() == expected.piece_map()


def find_opponent_reply(
    current: chess.Board,
    observed: chess.Board,
) -> chess.Board | None:
    """Return observed position only if it is exactly one legal opponent move later."""
    if same_position(current, observed):
        return current.copy(stack=False)
    if current.turn == observed.turn:
        return None
    for move in current.legal_moves:
        candidate = current.copy(stack=False)
        candidate.push(move)
        if same_position(candidate, observed):
            return candidate
    return None
