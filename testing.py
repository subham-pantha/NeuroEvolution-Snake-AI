import pygame
import random
import cupy as cp
import numpy as np

# Directions
# Using (x, y) vectors: Right=(1,0), Left=(-1,0), Up=(0,-1), Down=(0,1)
BLOCK_SIZE = 20
SPEED = 500
import pygame
pygame.init()
if not pygame.font.get_init():
    pygame.font.init()
class SnakeGameAI:
    
    def __init__(self, w=640, h=480, pop_size=1):
        self.w = w
        self.h = h
        self.pop_size = pop_size
        self.display = pygame.display.set_mode((self.w, self.h))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 25)
     

    def reset_all(self):
        """Resets all 100 snakes and returns a (100, 14) state matrix"""
        self.heads = [[self.w/2, self.h/2] for _ in range(self.pop_size)]
        self.directions = [(1, 0)] * self.pop_size
        self.snakes = [[list(self.heads[i]), 
                        [self.heads[i][0]-BLOCK_SIZE, self.heads[i][1]],
                        [self.heads[i][0]-(2*BLOCK_SIZE), self.heads[i][1]]] 
                       for i in range(self.pop_size)]
        self.scores = np.zeros(self.pop_size)
        self.foods = []
        for i in range(self.pop_size):
            self.foods.append(self._place_food_for_index(i))
        
        self.frame_iterations = np.zeros(self.pop_size)
        self.is_alive = np.ones(self.pop_size, dtype=bool)

        return self.get_all_states()


    def is_collision_single(self, i, pt=None):
        if pt is None:
            pt = self.heads[i]
        # Hits boundary
        if pt[0] > self.w - BLOCK_SIZE or pt[0] < 0 or pt[1] > self.h - BLOCK_SIZE or pt[1] < 0:
            return True
        # Hits its own specific body
        if pt in self.snakes[i][1:]:
            return True
        return False

    def _place_food_for_index(self, i):
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        food = [x, y]
        # Check if food spawned inside THIS snake's body
        if food in self.snakes[i]:
            return self._place_food_for_index(i)
        return food


    def _move_single(self, i, action):
        # Clockwise: Right, Down, Left, Up
        clock_wise = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        idx = clock_wise.index(self.directions[i])
    
        if np.array_equal(action, [1, 0, 0]): # Straight
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]): # Right Turn
            new_dir = clock_wise[(idx + 1) % 4]
        else: # Left Turn
            new_dir = clock_wise[(idx - 1) % 4]
    
        self.directions[i] = new_dir
        self.heads[i][0] += self.directions[i][0] * BLOCK_SIZE
        self.heads[i][1] += self.directions[i][1] * BLOCK_SIZE

    def _update_ui(self, top_indices):
        """ The method that draws the game and the live score """
        self.display.fill((0, 0, 0)) 
        
        for idx in top_indices:
            if not self.is_alive[idx]: continue
            
            # Draw Snake (Gold)
            for pt in self.snakes[idx]:
                pygame.draw.rect(self.display, (255, 215, 0), 
                                 pygame.Rect(pt[0], pt[1], BLOCK_SIZE, BLOCK_SIZE))
            
            # Draw Food (Red)
            food = self.foods[idx]
            pygame.draw.rect(self.display, (255, 0, 0), 
                             pygame.Rect(food[0], food[1], BLOCK_SIZE, BLOCK_SIZE))

        # Render Score
        current_score = int(self.scores[0])
        score_txt = self.font.render(f"Score: {current_score}", True, (255, 255, 255))
        self.display.blit(score_txt, [10, 10])
        
        pygame.display.flip()
        pygame.event.pump()


    
    def step_all(self, actions):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit() # Uninitialize pygame
                sys.exit()    # Force the python script to stop
        """
        actions: list or array of length 100, e.g. [0, 2, 1, 0...]
        Returns: (states, rewards, dones) as NumPy arrays
        """
        rewards = np.zeros(self.pop_size)
        dones = np.zeros(self.pop_size, dtype=bool)

        for i in range(self.pop_size):
            if not self.is_alive[i]:
                dones[i] = True
                continue
            
            self.frame_iterations[i] += 1
            
            # 1. Translate action index (0,1,2) to [1,0,0] style for your existing _move
            # Since your _move handles one at a time, we'll call it per snake
            action_vec = [0, 0, 0]
            action_vec[actions[i]] = 1
            
            # Use your existing logic (modified slightly to use indices)
            self._move_single(i, action_vec)
            self.snakes[i].insert(0, list(self.heads[i]))

            # 2. Check Collision
            if self.is_collision_single(i) or self.frame_iterations[i] > 100 * len(self.snakes[i]):
                self.is_alive[i] = False
                dones[i] = True
                rewards[i] = -15
            else:
                # 3. Food Logic
                if self.heads[i] == self.foods[i]:
                    self.scores[i] += 1
                    rewards[i] = 25
                    self.foods[i] = self._place_food_for_index(i)
                else:
                    self.snakes[i].pop()
                    rewards[i] = -1 # Small living penalty

        return self.get_all_states(), rewards, dones

    def get_all_states(self):
        """Returns a (100, 14) matrix of inputs"""
        states = []
        for i in range(self.pop_size):
            # We reuse your existing get_state logic per snake
            
            states.append(self.get_state_single(i))
        return np.array(states)



    def get_state_single(self, i):
        # 1. Get the specific data for snake i
        head = self.heads[i]
        direction = self.directions[i]
        food = self.foods[i]
        snake_body = self.snakes[i]
    
        # 2. Define surrounding points
        point_l = [head[0] - BLOCK_SIZE, head[1]]
        point_r = [head[0] + BLOCK_SIZE, head[1]]
        point_u = [head[0], head[1] - BLOCK_SIZE]
        point_d = [head[0], head[1] + BLOCK_SIZE]
        
        # 3. Boolean Directions
        dir_l = direction == (-1, 0)
        dir_r = direction == (1, 0)
        dir_u = direction == (0, -1)
        dir_d = direction == (0, 1)
    
        # 4. Create the 14-bit State Vector
        state = [
            # --- DANGER (1-bit immediate) ---
            # Danger straight
            (dir_r and self.is_collision_single(i, point_r)) or 
            (dir_l and self.is_collision_single(i, point_l)) or 
            (dir_u and self.is_collision_single(i, point_u)) or 
            (dir_d and self.is_collision_single(i, point_d)),
    
            # Danger right
            (dir_u and self.is_collision_single(i, point_r)) or 
            (dir_d and self.is_collision_single(i, point_l)) or 
            (dir_l and self.is_collision_single(i, point_u)) or 
            (dir_r and self.is_collision_single(i, point_d)),
    
            # Danger left
            (dir_d and self.is_collision_single(i, point_r)) or 
            (dir_u and self.is_collision_single(i, point_l)) or 
            (dir_r and self.is_collision_single(i, point_u)) or 
            (dir_l and self.is_collision_single(i, point_d)),
    
    
            # --- CURRENT DIRECTION (4 bits) ---
            dir_l, dir_r, dir_u, dir_d,
            
            # --- FOOD LOCATION (4 bits) ---
            food[0] < head[0],  # food left
            food[0] > head[0],  # food right
            food[1] < head[1],  # food up
            food[1] > head[1]   # food down
        ]
    
        return np.array(state, dtype=int)


class SnakeNet_GPU:
    def __init__(self, input_size=11, hidden_size=10, output_size=3, pop_size=1):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pop_size = pop_size
        self.total_size = (input_size * hidden_size) + hidden_size + (hidden_size * output_size) + output_size

    def random_dna(self):
        # We create DNA on CPU initially, or move to GPU immediately
        w1 = cp.random.randn(self.input_size, self.hidden_size) * cp.sqrt(2.0 / self.input_size)
        b1 = cp.zeros(self.hidden_size)
        w2 = cp.random.randn(self.hidden_size, self.output_size) * cp.sqrt(2.0 / self.hidden_size)
        b2 = cp.zeros(self.output_size)
        return cp.concatenate([w1.ravel(), b1, w2.ravel(), b2])

    def forward_all(self, all_inputs, population_dna):
        """ This is the heart of the 4060 computation """
        # Ensure inputs are on GPU
        if isinstance(all_inputs, np.ndarray):
            all_inputs = cp.array(all_inputs)

        # 1. UNPACK LAYER 1
        w1_end = self.input_size * self.hidden_size
        b1_end = w1_end + self.hidden_size
        W1 = population_dna[:, :w1_end].reshape(self.pop_size, self.input_size, self.hidden_size)
        B1 = population_dna[:, w1_end : b1_end].reshape(self.pop_size, 1, self.hidden_size)
    
        # 2. UNPACK LAYER 2
        w2_end = b1_end + (self.hidden_size * self.output_size)
        W2 = population_dna[:, b1_end : w2_end].reshape(self.pop_size, self.hidden_size, self.output_size)
        B2 = population_dna[:, w2_end:].reshape(self.pop_size, 1, self.output_size)
    
        # 3. GPU BATCH INFERENCE
        X = all_inputs[:, cp.newaxis, :] 
        hidden = cp.maximum(0, cp.matmul(X, W1) + B1) # ReLU on GPU
        output = cp.matmul(hidden, W2) + B2
    
        # Get actions and bring back to CPU for the environment loop
        return cp.argmax(output, axis=2).flatten().get() # .get() moves data back to CPU
    




if __name__ == "__main__":
    FILENAME = "snake_path.npy"
    INPUT_SIZE  = 11   # ← must match exactly what you trained with
    HIDDEN_SIZE = 10   # ← must match
    OUTPUT_SIZE = 3    # ← must match

    # Correct: load with numpy, then move to GPU
    best_dna_np = np.load(FILENAME)
    print(f"DNA length: {best_dna_np.shape[0]}")
    
    # Verify it matches your architecture
    expected = INPUT_SIZE*HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE*OUTPUT_SIZE + OUTPUT_SIZE
    assert best_dna_np.shape[0] == expected, \
        f"DNA size {best_dna_np.shape[0]} != expected {expected}. Wrong input_size?"

    best_dna = cp.array(best_dna_np)
    test_pop  = best_dna.reshape(1, -1)

    env   = SnakeGameAI(pop_size=1)
    brain = SnakeNet_GPU(input_size=INPUT_SIZE,
                         hidden_size=HIDDEN_SIZE,
                         output_size=OUTPUT_SIZE,
                         pop_size=1)

    for trial in range(1, 201):
        state = env.reset_all()
        done  = False

        while not done:
            # Fix dtype: must be float32, not int
            state_f = state.astype(np.float32)

            action = brain.forward_all(state_f, test_pop)
            state, reward, dones = env.step_all(action)
            env._update_ui([0])
            env.clock.tick(20)

            if dones[0]:
                print(f"Trial {trial} | Score: {int(env.scores[0])}")
                done = True

        pygame.time.wait(500)

    pygame.quit()