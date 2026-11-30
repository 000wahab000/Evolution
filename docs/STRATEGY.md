---
name: Evolution-1
last_updated: 2026-09-02
---

# Evolution-1 Strategy

## Purpose

Complex continuous motor control and artificial life are notoriously difficult to explore without heavyweight reinforcement learning infrastructure and opaque reward tuning. Evolution-1 exists to make physical locomotion, morphology evolution, and multi-agent dynamics transparent, fast to iterate, and understandable from first principles.

## Positioning

A lightweight, zero-bloat 2D physics evolutionary laboratory combining Central Pattern Generators (CPGs), direct multi-core genetic algorithms, and real-time browser telemetry without heavy ML dependencies.

## Users

**Primary:** Autonomous systems & AI researcher - They are hiring Evolution-1 to rapidly test and visualize emergent locomotion, morphology adaptation, and competitive multi-agent dynamics.

## Boundaries

- Keep the 2D core free of heavy deep-RL frameworks (PyTorch RL / Ray / Stable-Baselines) when lightweight genetic algorithms, ES, and CPGs solve the gait efficiently; isolate 3D GPU RL experiments cleanly in `mjx/` and `notebooks/colab_mjx.ipynb`.
- No AI-slop anti-patterns (redundant type casting, `copy.deepcopy` on neural models, scalar NumPy trig inside high-frequency physics steps). Core simulation enforces zero-allocation loops and closed-form math.
- No generic AI-slop UI aesthetics (glowing purple gradients, aurora blobs, blurred drop-shadow cards). Interface remains industrial, high-contrast, brutalist, and data-dense.

_Resist a change when:_ It adds complex black-box abstractions or slows down rollout throughput for negligible gait improvement.

## Key metrics

- **Forward Displacement (px)** - Torso x-axis displacement achieved before episode termination (measured in physics simulation).
- **Fall Termination Rate (%)** - Percentage of population rollouts terminated early due to torso ground contact or severe tilt.
- **Population Diversity (σ)** - Standard deviation across neural network weights in the active population to monitor genetic stagnation.
- **Evaluation Throughput (genomes/s)** - Number of simulated episodes executed per second across multi-core CPU workers.

## Tracks

### Locomotion & Morphology Pipeline

- **v1-v2 (Completed):** 2D Pymunk quadruped physics, CPG rhythm coordination, multi-core GA rollout optimization, and live SSE browser canvas streaming.
- **v3 (Active Focus):** Procedural undulating terrain — continuous, smoothly linked physics segments with progressive difficulty scaling (hills become steeper as distance $x$ increases), zero static obstacles.
- **v4-v6 (Planned):** Horse and rider morphology adaptation (v4), vision & sensory integration (v5), and multi-agent competitive battle arenas (v6).

_Why it serves the approach:_ Progressively increases behavioral and physical adaptation challenges without adding heavyweight RL frameworks.

### High-Throughput Evolutionary Engine

Optimizing parallel rollout execution, headless state serialization, and multi-core multiprocessing to keep training iterations under seconds.

_Why it serves the approach:_ Fast iteration speed allows rapid hypothesis testing and immediate visual feedback.

### Multi-Agent Battle Arena

Building competitive multi-creature physics environments (v6) where agents evolve combat tactics, balance retention under collision, and target engagement.

_Why it serves the approach:_ Replaces static reward engineering with open-ended competitive co-evolution.

## Brand

**One-liner:** Lightweight evolutionary physics lab for emergent quadruped locomotion and competitive artificial life.
