# Snake AI with Q-learning 🐍

**A snake that teaches itself to play — no rules, no neural network, just trial, error, and a table of numbers.**

At first the snake moves randomly and dies almost immediately. After 6,000 games of practice, it eats an average of about **16 food pieces per game** — it learned purely from rewards and punishments.

![output](assets/output.svg)

*Top: the learning curve — score per game (light green) and the average of the last 100 games (dark green). Bottom: snapshots from one game played after training (dark green = head, red = food).*

## What it does

- Plays Snake on a 10×10 grid, written from scratch in plain Python (no game library).
- Learns with **tabular Q-learning**, a classic reinforcement learning algorithm.
- Trains for 6,000 games, prints its progress every 1,000 games, then plays one final game using only what it learned.
- Saves the figure above to `assets/output.svg` (and `assets/output.png`).

## How Q-learning works (in simple words)

Think of it like training a pet with treats:

1. **State** — what the snake can "see". It doesn't see the whole board, only 11 yes/no answers: *Is there danger straight / right / left? Which way am I facing? Where is the food relative to my head?* That's only 2¹¹ = 2,048 possible situations.
2. **Action** — one of 3 relative moves: go straight, turn right, or turn left.
3. **Reward** — +10 for eating food, −10 for dying, and −0.1 for every step (so it doesn't waste time wandering).
4. **Q-table** — a table with 2,048 rows (situations) × 3 columns (actions). Each cell stores a guess: *"How much total future reward will I get if I do this here?"* All guesses start at 0.
5. **Learning** — after every move, the guess is corrected a little towards what actually happened:

   ```
   target   = reward + 0.9 × (best guess for the next situation)
   new guess = old guess + 0.1 × (target − old guess)
   ```

6. **Explore vs. exploit** — early on the snake mostly moves randomly (*exploring*) so it discovers what works. Over time it explores less and less (this is the "epsilon" value decaying from 1.0 to 0.01) and mostly picks the move with the highest guess (*exploiting* what it learned).

Nobody ever told it "food is good" or "walls are bad" — those ideas emerge from the rewards alone.

## How to run

```bash
pip install numpy matplotlib
python3 snake_ai.py
```

That's it. Training takes well under a minute on a normal laptop CPU. The random seed is fixed (42), so you get the same result every run. Try changing `EPISODES`, `BOARD_SIZE`, or the rewards at the top of `snake_ai.py` and see how learning changes.

## Results

From an actual run of this exact code:

| Metric | Score |
|---|---|
| Average score, first 100 games | **0.17** |
| Average score, last 100 games | **15.91** |
| Best score in any single game | **37** |
| Score in one greedy game after training | **15** |

The snake goes from eating almost nothing (random flailing) to consistently eating ~16 pieces per game. It still dies eventually — with only 11 yes/no inputs it can't see traps its own long body creates, which is exactly the limitation that bigger methods (like Deep Q-Networks) were invented to solve.

## Tech

Python · NumPy (Q-table) · Matplotlib (figure). No PyTorch, no scikit-learn — the learning loop itself is only a few dozen lines.
