from __future__ import annotations

from collections.abc import Mapping

import chess


def grid_to_fen(
    grid: Mapping[tuple[int, int], str | None],
    turn: chess.Color = chess.WHITE,
) -> str:
    rows: list[str] = []
    for row in range(8):
        empty_count = 0
        parts: list[str] = []
        for col in range(8):
            piece = grid.get((row, col))
            if piece is None:
                raise ValueError(f"Uncertain square at row {row}, column {col}")
            if piece == ".":
                empty_count += 1
            else:
                if piece not in "KQRBNPkqrbnp":
                    raise ValueError(f"Invalid piece symbol: {piece!r}")
                if empty_count:
                    parts.append(str(empty_count))
                    empty_count = 0
                parts.append(piece)
        if empty_count:
            parts.append(str(empty_count))
        rows.append("".join(parts))
    return f"{'/'.join(rows)} {'w' if turn else 'b'} - - 0 1"


def validate_fen(fen: str) -> tuple[bool, chess.Board | str]:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return False, str(exc)
    return board.is_valid(), board
