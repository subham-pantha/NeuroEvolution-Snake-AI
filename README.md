# NeuroEvolution Snake AI (GPU)

This repository implements a GPU-accelerated Snake AI using NeuroEvolution (Genetic Algorithm) in Python.

## Overview

- `agent.py`: GPU batch neural network and evolution logic with `cupy`.
- `env.py`: GPU Snake environment (`SnakeGameAI_GPU`) with vectorized population simulation.
- `Training.py`: training loop that evolves a population of snake agents using the best fitness.
- `testing.py`: single-agent rendering loop (pygame) that loads pretrained DNA from `snake_path.npy`.
- `snake_path.npy`: Trained weights
- `tensor_board.jpeg`: Snake representaion as number in a board during training.


## Requirements

- Python 3.8+
- CUDA-enabled GPU (recommended)
- `cupy` (GPU numpy replacement)
- `numpy`
- `pygame`

Install with:

```bash
pip install numpy pygame
# GPU-specific cupy, e.g., for CUDA 12.3:
pip install cupy-cuda12x
```

## NeuroEvolution approach

This implementation uses:

- Population-based genetic algorithm
- DNA representing flattened NN weights/biases
- Selection + elitism + crossover + mutation
- Batch GPU inference (`cupy`) for high throughput

## Training

Open `Training.py` and run:

```bash
python Training.py
```

This performs `300` generations by default and prints metrics every 10 generations.

### Save best DNA to `snake_path.npy`

`testing.py` expects a `snake_path.npy` file with one best DNA vector:

```python
import numpy as np
# After training, take best_dna from population numpy and save
np.save('snake_path.npy', best_dna_np)
```

A minimal example inside `Training.py` can be:

```python
from agent import SnakeNet_GPU
from env import SnakeGameAI_GPU
import cupy as cp
import numpy as np

brain = SnakeNet_GPU()
env = SnakeGameAI_GPU()
population = cp.stack([brain.random_dna() for _ in range(env.pop_size)])

best_dna = None
best_score = 0
for gen in range(301):
    population, max_score = brain.evolve(env, population)
    if max_score > best_score:
        best_score = max_score
        best_dna = population[0].get()  # convert to numpy
    if gen % 10 == 0:
        print(f"Gen {gen} | Best Score: {max_score}")

np.save('snake_path.npy', best_dna)
```

## Testing with `testing.py`

1. Ensure `snake_path.npy` exists and is correct (shape `11*10 + 10 + 10*3 + 3 = 183`).
2. Run:

```bash
python testing.py
```

This launches a pygame window to visualize the learned agent with `SnakeGameAI` (single-agent mode).

## Notes

- `Training.py` uses `SnakeNet_GPU` and `SnakeGameAI_GPU` for batch evolution.
- `testing.py` uses CPU+pygame mode with `SnakeNet_GPU` (pop_size=1) for display.
- If `snake_path.npy` is missing, run training and save best weights first.

## Troubleshooting

- `AssertionError: DNA size ...` means mismatch between `INPUT_SIZE`, `HIDDEN_SIZE`, `OUTPUT_SIZE` and loaded file.
- If GPU memory is insufficient, try reducing `pop_size` in `SnakeGameAI_GPU` and `SnakeNet_GPU`.

---

## Quick links

- `agent.py`: NeuroEvolution training logic
- `env.py`: GPU game state + dynamics
- `Training.py`: main training loop
- `testing.py`: visualization and human-friendly gameplay

## Tensor Board
![Alt text for the image](tensor_board.jpeg)   
