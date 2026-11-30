from __future__ import annotations

from pathlib import Path

import chess
import chess.engine


class ChessEngine:
    def __init__(
        self,
        engine_path: str | Path,
        threads: int = 1,
        hash_mb: int = 32,
        depth: int = 8,
    ) -> None:
        self.engine_path = Path(engine_path)
        self.threads = threads
        self.hash_mb = hash_mb
        self.depth = depth
        self.engine: chess.engine.SimpleEngine | None = None

    def start(self) -> None:
        if not self.engine_path.is_file():
            raise FileNotFoundError(f"Stockfish executable not found: {self.engine_path}")
        self.engine = chess.engine.SimpleEngine.popen_uci(
            str(self.engine_path),
            timeout=20,
        )
        self.engine.configure({"Threads": self.threads, "Hash": self.hash_mb})

    def best_move(self, board: chess.Board) -> tuple[chess.Move, str]:
        if self.engine is None:
            raise RuntimeError("Stockfish is not running")
        if not board.is_valid():
            raise ValueError("Refusing to analyze an invalid chess position")
        result = self.engine.play(
            board,
            chess.engine.Limit(depth=self.depth),
            info=chess.engine.INFO_SCORE,
        )
        if result.move is None or not board.is_legal(result.move):
            raise RuntimeError("Stockfish returned no legal move")
        score = result.info.get("score")
        if score is None:
            evaluation = "unavailable"
        else:
            pov = score.pov(board.turn)
            centipawns = pov.score()
            evaluation = (
                f"mate {pov.mate()}"
                if pov.is_mate()
                else (f"{centipawns / 100:+.2f}" if centipawns is not None else "unavailable")
            )
        return result.move, evaluation

    def close(self) -> None:
        if self.engine is not None:
            self.engine.quit()
            self.engine = None
