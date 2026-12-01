import numpy as np

# Standard Tetris board dimensions
BOARD_HEIGHT = 20
BOARD_WIDTH = 10

# shapes as row,col offsets to show how many cells are occupied for each shape.
PIECES = {
    "I": [(1, 0), (1, 1), (1, 2), (1, 3)],
    "O": [(0, 0), (0, 1), (1, 0), (1, 1)],
    "T": [(0, 1), (1, 0), (1, 1), (1, 2)],
    "S": [(0, 1), (0, 2), (1, 0), (1, 1)],
    "Z": [(0, 0), (0, 1), (1, 1), (1, 2)],
    "J": [(0, 0), (1, 0), (1, 1), (1, 2)],
    "L": [(0, 2), (1, 0), (1, 1), (1, 2)],
}
PIECE_NAMES = list(PIECES.keys())


def rotate_cells(cells, times: int):
    # math to rotate pieces by 90 degrees
    pts = np.array(cells, dtype=int)
    for _ in range(times % 4):
        pts = np.column_stack((pts[:, 1], -pts[:, 0]))
    pts[:, 0] -= pts[:, 0].min()
    pts[:, 1] -= pts[:, 1].min()
    return [(int(r), int(c)) for r, c in pts]


def extract_features(board: np.ndarray, lines_cleared: int) -> dict:
    # Extract features from the board for evaluation to help the network learning.
    occ = (board > 0).astype(int)
    heights = np.zeros(BOARD_WIDTH, dtype=int)
    holes = 0
    # calculate the heights of each column and the number of holes.
    for col in range(BOARD_WIDTH):
        filled = np.where(occ[:, col] == 1)[0]
        if len(filled) > 0:
            top_row = filled[0]
            heights[col] = BOARD_HEIGHT - top_row
            holes += int(np.sum(occ[top_row:, col] == 0))

    agg_height = int(np.sum(heights))
    max_height = int(np.max(heights))
    bumpiness = int(np.sum(np.abs(np.diff(heights))))

    #return a dictionary of features
    return {
        "lines_cleared": int(lines_cleared),
        "holes": holes,
        "bumpiness": bumpiness,
        "aggregate_height": agg_height,
        "max_height": max_height,
    }


class AfterStateTetrisEnv:
    # A simple Tetris environment that allows for after-state evaluation.

    #initialize the environment with a random number generator, an empty board, and sets piece info to 0
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=int)
        self.current_piece = None
        self.done = False
        self.total_lines = 0
        self.pieces_placed = 0

    #reset the environment to its initial state, optionally with a specific seed for reproducibility
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=int)
        self.done = False
        self.total_lines = 0
        self.pieces_placed = 0
        self.current_piece = self._sample_piece()
        return self.board.copy(), self.current_piece

    
    def _sample_piece(self) -> str:
        return str(self.rng.choice(PIECE_NAMES))

    #check if a piece can be placed on the board at a specific row and column
    def _can_place(self, board: np.ndarray, cells, top_r: int, left_c: int) -> bool:
        for dr, dc in cells:
            r = top_r + dr
            c = left_c + dc
            if c < 0 or c >= BOARD_WIDTH or r >= BOARD_HEIGHT:
                return False
            if r >= 0 and board[r, c] != 0:
                return False
        return True

    #find the lowest valid starting row from the top for a piece; return None if spawn is blocked
    def _drop_row(self, board: np.ndarray, cells, left_c: int) -> int | None:
        start_r = -max(r for r, _ in cells) - 1
        if not self._can_place(board, cells, start_r, left_c):
            # try row 0 in case piece fits at top
            if not self._can_place(board, cells, 0, left_c):
                return None
            r = 0
        else:
            r = start_r

        while self._can_place(board, cells, r + 1, left_c):
            r += 1
        return r

    #clear any full lines from the board and return the new board and number of cleared lines
    def _clear_lines(self, board: np.ndarray):
        full_rows = np.all(board != 0, axis=1)
        cleared = int(np.sum(full_rows))
        if cleared > 0:
            remaining = board[~full_rows]
            padding = np.zeros((cleared, BOARD_WIDTH), dtype=int)
            board = np.vstack((padding, remaining))
        return board, cleared

    #get all possible next states for the current piece, including rotation and column placement
    def get_candidate_states(self, piece: str | None = None):
        piece = piece or self.current_piece
        base_cells = PIECES[piece]
        candidates = []

        num_rots = 1 if piece == "O" else (2 if piece in ("I", "S", "Z") else 4)
        for rot in range(num_rots):
            cells = rotate_cells(base_cells, rot)
            piece_width = max(c for _, c in cells) + 1
            for col in range(BOARD_WIDTH - piece_width + 1):
                land_r = self._drop_row(self.board, cells, col)
                if land_r is None:
                    continue

                next_board = self.board.copy()
                topped_out = False
                for dr, dc in cells:
                    rr = land_r + dr
                    cc = col + dc
                    if rr < 0:
                        topped_out = True
                    else:
                        next_board[rr, cc] = 1

                next_board, cleared = self._clear_lines(next_board)
                feats = extract_features(next_board, cleared)
                candidates.append(
                    {
                        "rotation": rot,
                        "col": col,
                        "next_board": next_board,
                        "features": feats,
                        "game_over": topped_out,
                    }
                )

        return candidates

    #apply a chosen (rotation, col) placement for the current piece
    def step(self, rotation: int, col: int):
        if self.done:
            raise RuntimeError("Episode is finished; call reset() first.")

        cells = rotate_cells(PIECES[self.current_piece], rotation)
        land_r = self._drop_row(self.board, cells, col)

        if land_r is None:
            self.done = True
            return self.board.copy(), 0, True, extract_features(self.board, 0)

        topped_out = False
        for dr, dc in cells:
            rr = land_r + dr
            cc = col + dc
            if rr < 0:
                topped_out = True
            else:
                self.board[rr, cc] = 1

        self.board, cleared = self._clear_lines(self.board)
        self.total_lines += cleared
        self.pieces_placed += 1
        self.done = topped_out

        if not self.done:
            self.current_piece = self._sample_piece()

        feats = extract_features(self.board, cleared)
        return self.board.copy(), cleared, self.done, feats