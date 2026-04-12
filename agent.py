
class SnakeNet_GPU:
    def __init__(self, input_size=11, hidden_size=10, output_size=3, pop_size=30000, mut_rate=0.08, mut_strength=0.5):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.mut_strength = mut_strength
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
        #if isinstance(all_inputs, np.ndarray):
        #all_inputs = cp.array(all_inputs)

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
        X = all_inputs[:, cp.newaxis, :]  #changes the 2-d input to 3-d => [pop_size,1,input_size]
        hidden = cp.maximum(0, cp.matmul(X, W1) + B1) # ReLU on GPU
        output = cp.matmul(hidden, W2) + B2
    
        # Get actions and bring back to CPU for the environment loop
        return cp.argmax(output, axis=2).flatten() # stays on GPU

    def mutate_batch(self, dna_batch):
        mask = cp.random.rand(*dna_batch.shape) < self.mut_rate
        noise = cp.random.randn(*dna_batch.shape) * self.mut_strength
        dna_batch += (mask * noise)
        return dna_batch

    def run_generation(self, population, env):
        all_states = env.reset_all()        # (N,11) CuPy — on GPU already
        steps      = cp.zeros(self.pop_size, dtype=cp.float32)
        step_count = 0
        while True:
            step_count += 1
            # Forward pass — states already on GPU, no transfer needed
            actions = self.forward_all(all_states, population)  # (N,) numpy
    
            # Environment step
            all_states, dones = env.step_all(actions)           # dones on GPU
    
            alive = env.is_alive
            steps += alive.astype(cp.float32)

            if step_count % 10 == 0 and not env.any_alive():
                break
    
        # Fitness — all on GPU
        #scr      = env.scores                          # CuPy array
        #safe_scr = cp.minimum(scr, 20)
    
        fitness = env.scores * 500 + env.rewards
    
        return fitness   
        
    def evolve(self, env, population):
        # 1. EVALUATION
        fitness = self.run_generation(population, env)
        
        # 2. SELECTION 
        indices = cp.argsort(fitness)[::-1]
        sorted_pop = population[indices]
        
        # 3. ELITISM
        new_pop = cp.zeros_like(population)
        elite_limit = int(self.pop_size * 0.1)
        new_pop[:elite_limit] = sorted_pop[:elite_limit]

        num_to_create = self.pop_size - elite_limit
        pool_size = int(self.pop_size * 0.3)

        idx_p1 = cp.random.randint(0, pool_size, size=num_to_create)
        idx_p2 = cp.random.randint(0, pool_size, size=num_to_create)

        parents1 = sorted_pop[idx_p1]
        parents2 = sorted_pop[idx_p2]

        # 5. VECTORIZED CROSSOVER (Reproduction)
        # Instead of one split point per child, we can even randomize 
        # split points for the entire batch at once
        split_indices = cp.random.randint(0, self.total_size, size=(num_to_create, 1))
        # Create a mask: True where column index < split_index for that row
        column_indices = cp.arange(self.total_size)
        mask = column_indices < split_indices
        
        # Create all children at once using the mask
        # Where mask is True, take from Parent 1; where False, take from Parent 2
        new_pop[elite_limit:] = cp.where(mask, parents1, parents2)
        
        
        # 5. MUTATION (Batch on GPU)
        new_pop[elite_limit:] = self.mutate_batch(new_pop[elite_limit:])
        
        return new_pop, cp.max(env.scores)
