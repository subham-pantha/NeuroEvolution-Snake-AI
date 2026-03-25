## %%time
from agent import SnakeNet_GPU
from env import SnakeGameAI_GPU
brain = SnakeNet_GPU()
env = SnakeGameAI_GPU()
population = cp.stack([brain.random_dna() for _ in range(env.pop_size)])  # size: pop_size * total_size
# Run for 1000 generations
for gen in range(301):
    population, best_score = brain.evolve(env, population)
    if gen % 10 == 0:
        print(f"Gen {gen} | Best Score: {best_score}")