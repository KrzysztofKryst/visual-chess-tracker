from __future__ import annotations

import chess
import numpy as np

class MoveAnalizer:
    BOARD_GRID_SIZE = 8
    TOP_RANK_INDEX = 7
    PROMOTION_PIECES = (
        chess.QUEEN,
        chess.ROOK,
        chess.BISHOP,
        chess.KNIGHT,
    )

    def __init__(self, initial_occupancy = None):
        self._board = chess.Board()
        self._moves: list[str] = []
        self._previous_occupancy = None

        if initial_occupancy is not None:
            self._validate_occupancy(initial_occupancy)
            self._previous_occupancy = initial_occupancy.astype(bool).copy()

    @classmethod
    def _validate_occupancy(cls, occupancy):
        expected_shape = (cls.BOARD_GRID_SIZE, cls.BOARD_GRID_SIZE)
        if not isinstance(occupancy, np.ndarray) or occupancy.shape != expected_shape:
            raise ValueError(f"Oczekiwano tablicy occupancy o wymiarach {expected_shape}.")

    @classmethod
    def _cell_to_square(cls, row, col):
        return chess.square(col, cls.TOP_RANK_INDEX - row)

    def _find_legal_move(self, disappeared, appeared):
        for from_sq in disappeared:
            for to_sq in appeared:
                move = chess.Move(from_sq, to_sq)
                if move in self._board.legal_moves:
                    return move

                for promo in self.PROMOTION_PIECES:
                    promo_move = chess.Move(from_sq, to_sq, promotion=promo)
                    if promo_move in self._board.legal_moves:
                        return promo_move


        for from_sq in disappeared:
            for legal_move in self._board.legal_moves:
                if legal_move.from_square == from_sq and legal_move.to_square in appeared:
                    return legal_move

        return None

    def next_move(self, occupancy):
        self._validate_occupancy(occupancy)
        current = occupancy.astype(bool)

        if self._previous_occupancy is None:
            self._previous_occupancy = current.copy()
            return False

        if np.array_equal(current, self._previous_occupancy):
            return False

        disappeared = []
        appeared = []

        for row in range(self.BOARD_GRID_SIZE):
            for col in range(self.BOARD_GRID_SIZE):
                was_occupied = bool(self._previous_occupancy[row, col])
                is_occupied = bool(current[row, col])
                if was_occupied and not is_occupied:
                    disappeared.append(self._cell_to_square(row, col))
                elif not was_occupied and is_occupied:
                    appeared.append(self._cell_to_square(row, col))

        move = self._find_legal_move(disappeared, appeared)
        if move is None:
            return False

        self._board.push(move)
        self._moves.append(move.uci())
        self._previous_occupancy = current.copy()
        return True

    def is_checkmate(self):
        return self._board.is_checkmate()

    def moves(self):
        return list(self._moves)

    def get_moves(self):
        return list(self._moves)

    def fen(self):
        return self._board.fen()