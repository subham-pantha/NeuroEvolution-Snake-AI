import cupy as cp
import numpy as np

BLOCK_SIZE = 20

class SnakeGameAI_GPU:
    def __init__(self, w=640, h=480, pop_size=10000):
        self.w        = w
        self.h        = h
        self.pop_size = pop_size
        self.cols     = w // BLOCK_SIZE   # 32
        self.rows     = h // BLOCK_SIZE   # 24

    def reset_all(self):
        N, R, C = self.pop_size, self.rows, self.cols
        cx = C // 2   # 16
        cy = R // 2   # 12

        # ── Head position (grid coords, not pixels) ──────────
        # shape: (N, 2)  col=x, row=y
        self.heads = cp.zeros((N, 2), dtype=cp.int32)
        self.heads[:, 0] = cx      # col
        self.heads[:, 1] = cy      # row

        # ── Direction as (dx, dy) index ──────────────────────
        # 0=Right 1=Down 2=Left 3=Up
        # dx_table[dir], dy_table[dir]
        self.dx_table = cp.array([ 1,  0, -1,  0], dtype=cp.int32)
        self.dy_table = cp.array([ 0,  1,  0, -1], dtype=cp.int32)
        self.dirs = cp.zeros(N, dtype=cp.int32)   # all start going Right (0)

        # ── Occupancy board ──────────────────────────────────
        # board[i, row, col] = steps_remaining before this cell is vacated
        # When snake moves: head cell = body_length, all others -= 1
        # Cell is occupied if board[i,r,c] > 0
        self.board = cp.zeros((N, R, C), dtype=cp.int32)

        # Place initial 3-cell body
        # Head at (cx, cy), body at (cx-1,cy), (cx-2,cy)
        self.body_length = cp.full(N, 3, dtype=cp.int32)
        self.board[:, cy, cx]   = 3
        self.board[:, cy, cx-1] = 2
        self.board[:, cy, cx-2] = 1

        # ── Food ─────────────────────────────────────────────
        snake_idx = cp.arange(self.pop_size)
        self.food_col = cp.random.randint(0, C, size=N, dtype=cp.int32)
        self.food_row = cp.random.randint(0, R, size=N, dtype=cp.int32)
        is_bad = self.board[snake_idx, self.food_row, self.food_col] > 0

        while is_bad.any():
            # Only generate new coordinates for the "bad" ones
            new_rows = cp.random.randint(0, R, size=N, dtype=cp.int32)
            new_cols = cp.random.randint(0, C, size=N, dtype=cp.int32)
            
            # cp.where acts like an "if-else" for the whole array
            self.food_row = cp.where(is_bad, new_rows, self.food_row)
            self.food_col = cp.where(is_bad, new_cols, self.food_col)
            
            # Re-check only the ones we just changed
            is_bad = self.board[snake_idx, self.food_row, self.food_col] > 0 

        # ── Tracking ─────────────────────────────────────────
        self.scores          = cp.zeros(N, dtype=cp.float32)
        self.rewards          = cp.zeros(N, dtype=cp.float32)
        self.frame_iters     = cp.zeros(N, dtype=cp.int32)
        self.is_alive        = cp.ones(N,  dtype=cp.bool_)

        return self.get_all_states()

    # ─────────────────────────────────────────────────────────
    def step_all(self, actions):
        """
        actions : (N,) numpy array — 0=straight, 1=right, 2=left
        Everything runs on GPU as tensor operations.
        """
        N = self.pop_size
        actions_gpu = actions

        # ── 1. Compute new direction ──────────────────────────
        # Turn table: new_dir = (old_dir + turn) % 4
        # straight=0 → +0,  right-turn=1 → +1,  left-turn=2 → -1 (%4=3)
        turn = cp.where(actions_gpu == 1,  1,
               cp.where(actions_gpu == 2, -1, 0))
        new_dirs = (self.dirs + turn) % 4

        # Only update direction for alive snakes
        self.dirs = cp.where(self.is_alive, new_dirs, self.dirs)

        # ── 2. Compute new head position ─────────────────────
        dx = self.dx_table[self.dirs]   # (N,)
        dy = self.dy_table[self.dirs]   # (N,)

        new_col = self.heads[:, 0] + dx   # (N,)
        new_row = self.heads[:, 1] + dy   # (N,)

        # ── 3. Collision detection — all on GPU ───────────────
        # Wall hit
        wall_hit = ((new_col < 0) | (new_col >= self.cols) |
                    (new_row < 0) | (new_row >= self.rows))

        self.rewards -= (wall_hit & self.is_alive).astype(cp.float32) * 10

        # Body hit — clamp coords first to avoid index error
        safe_col = cp.clip(new_col, 0, self.cols - 1)
        safe_row = cp.clip(new_row, 0, self.rows - 1)
        snake_idx = cp.arange(N)
        body_hit  = self.board[snake_idx, safe_row, safe_col] > 0

        # Starvation
        MAX_STEPS_WITHOUT_FOOD = cp.int32(self.rows * self.cols * 2)  # ~1536
        starved = self.frame_iters > MAX_STEPS_WITHOUT_FOOD

        # Combined death condition
        died = self.is_alive & (wall_hit | body_hit | starved)
        self.is_alive &= ~died

        # ── 4. Move alive snakes ──────────────────────────────
        alive = self.is_alive   # (N,) bool

        # Decrement all board cells by 1 (tail moves forward)
        self.board = cp.maximum(0, self.board - alive[:, cp.newaxis, cp.newaxis].astype(cp.int32))

        # Place new head on board
        # Value = body_length (so it takes body_length steps to vacate)
        self.board[snake_idx[alive], 
                   safe_row[alive], 
                   safe_col[alive]] = self.body_length[alive]          #alive is [True, False, True, False] => snake_idx[alive] becomes [0, 2]


        # Update head position
        self.heads[:, 0] = cp.where(alive, new_col, self.heads[:, 0])
        self.heads[:, 1] = cp.where(alive, new_row, self.heads[:, 1])

        # Increment frame counter
        self.frame_iters += alive.astype(cp.int32)

        # ── 5. Food logic ─────────────────────────────────────
        ate_food = (alive &
                    (new_col == self.food_col) &
                    (new_row == self.food_row))
        

        # Grow snake (board value already placed as body_length)
        # For eating: don't decrement board this step → body_length + 1
        self.body_length += ate_food.astype(cp.int32)
        self.scores      += ate_food.astype(cp.float32)

        # Respawn food for snakes that ate
        if cp.any(ate_food):
            new_food_col = cp.random.randint(0, self.cols, size=N, dtype=cp.int32)
            new_food_row = cp.random.randint(0, self.rows, size=N, dtype=cp.int32)
            self.food_col = cp.where(ate_food, new_food_col, self.food_col)
            self.food_row = cp.where(ate_food, new_food_row, self.food_row)

        self.rewards += ate_food.astype(cp.float32) * 25
        self.rewards -= (~ate_food & alive).astype(cp.float32) * 0.1
            
        self.frame_iters = cp.where(ate_food, 0, self.frame_iters)

        # ── 6. Build returns ──────────────────────────────────
        dones = ~self.is_alive   # (N,) bool

        return self.get_all_states(), dones

    # ─────────────────────────────────────────────────────────
    def get_all_states(self):
        
        N = self.pop_size

        col = self.heads[:, 0]   # (N,)
        row = self.heads[:, 1]   # (N,)
        d   = self.dirs          # (N,)

        # Direction vectors for straight/right/left relative to current dir
        # straight = current dir
        # right    = (dir+1)%4
        # left     = (dir+3)%4
        d_s = d
        d_r = (d + 1) % 4
        d_l = (d + 3) % 4

        dx_s = self.dx_table[d_s]; dy_s = self.dy_table[d_s]
        dx_r = self.dx_table[d_r]; dy_r = self.dy_table[d_r]
        dx_l = self.dx_table[d_l]; dy_l = self.dy_table[d_l]

        def danger(dx, dy):
            nc = col + dx   # (N,)
            nr = row + dy   # (N,)
            # Wall
            wall = (nc < 0) | (nc >= self.cols) | (nr < 0) | (nr >= self.rows)
            # Body — clamp to avoid OOB index
            sc = cp.clip(nc, 0, self.cols - 1)
            sr = cp.clip(nr, 0, self.rows - 1)
            body = self.board[cp.arange(N), sr, sc] > 0
            return (wall | body).astype(cp.float32)

        danger_s = danger(dx_s, dy_s)   # (N,)
        danger_r = danger(dx_r, dy_r)
        danger_l = danger(dx_l, dy_l)

        # Direction one-hot
        dir_right = (d == 0).astype(cp.float32)
        dir_down  = (d == 1).astype(cp.float32)
        dir_left  = (d == 2).astype(cp.float32)
        dir_up    = (d == 3).astype(cp.float32)

        # Food relative direction
        food_right = (self.food_col > col).astype(cp.float32)
        food_left  = (self.food_col < col).astype(cp.float32)
        food_down  = (self.food_row > row).astype(cp.float32)
        food_up    = (self.food_row < row).astype(cp.float32)

        # Stack → (N, 11)  stays on GPU
        states = cp.stack([
            danger_s, danger_r, danger_l,
            dir_right, dir_down, dir_left, dir_up,
            food_right, food_left, food_down, food_up,
        ], axis=1)

        return states   # (N, 11) CuPy — no CPU transfer needed

    def any_alive(self):
        return bool(cp.any(self.is_alive))
