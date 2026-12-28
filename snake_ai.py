"""
Snake AI with Q-learning
========================

A snake learns to play on a 10 x 10 board using tabular Q-learning,
which is a simple form of reinforcement learning.

The snake is never told the rules like "go towards the food".
Instead it tries moves, gets rewards or punishments, and slowly
learns which move is good in which situation:

    +10  for eating food
    -10  for dying (hitting a wall or its own body)
     -0.1 for every normal step (so wasting time is slightly bad)

Run it with:
    python3 snake_ai.py

It trains for 6000 games, prints how much it improved, and saves a
picture of the learning curve + a few board snapshots in assets/.
"""

import os
import random

import matplotlib
matplotlib.use("Agg")          # "Agg" = draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# ----------------------------------------------------------------------
# Settings (change these and re-run to see what happens)
# ----------------------------------------------------------------------
BOARD_SIZE = 10        # board is 10 x 10 cells
EPISODES = 6000        # how many games the snake plays while learning
MAX_STEPS = 500        # stop a game after this many moves (avoids loops)

LEARNING_RATE = 0.1    # alpha: how fast new experience replaces old beliefs
DISCOUNT = 0.9         # gamma: how much future rewards matter (0 to 1)
EPSILON_START = 1.0    # at first, explore randomly 100% of the time
EPSILON_MIN = 0.01     # never explore less than 1% of the time
EPSILON_DECAY = 0.999  # multiply epsilon by this after every game

# Directions are numbered clockwise, so turning is just +1 or -1.
# Each direction is (change in x, change in y). Note: y grows downwards,
# like rows on a screen, so "down" is +1.
RIGHT, DOWN, LEFT, UP = 0, 1, 2, 3
DIRECTION_STEPS = [(1, 0), (0, 1), (-1, 0), (0, -1)]

# The snake only chooses between 3 relative moves, never absolute ones.
# That keeps the problem small and easy to learn.
STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2

# Fixed seeds make the run reproducible: same result every time.
random.seed(42)
np.random.seed(42)


# ----------------------------------------------------------------------
# The game
# ----------------------------------------------------------------------
class SnakeGame:
    """One game of Snake on a small grid. No graphics, just logic."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Start a fresh game: length-3 snake in the middle, facing right."""
        middle = BOARD_SIZE // 2
        # snake[0] is the head, the rest is the body behind it.
        self.snake = [(middle, middle), (middle - 1, middle), (middle - 2, middle)]
        self.direction = RIGHT
        self.score = 0          # score = number of food pieces eaten
        self.steps = 0
        self.food = self._place_food()
        return self.get_state()

    def _place_food(self):
        """Put food on a random empty cell."""
        empty_cells = [
            (x, y)
            for x in range(BOARD_SIZE)
            for y in range(BOARD_SIZE)
            if (x, y) not in self.snake
        ]
        return random.choice(empty_cells)

    def _is_danger(self, point):
        """True if moving onto this cell would kill the snake."""
        x, y = point
        if x < 0 or x >= BOARD_SIZE or y < 0 or y >= BOARD_SIZE:
            return True                      # outside the board = wall
        # The tail cell is safe: the tail moves away on the same step.
        return point in self.snake[1:-1]

    def get_state(self):
        """
        Describe the situation as 11 yes/no (boolean) answers.

        The snake does NOT see the whole board. It only knows:
          1-3.  Is there danger straight ahead / to the right / to the left?
          4-7.  Which direction am I facing? (right, down, left, up)
          8-11. Where is the food compared to my head?
                (food is to the left, right, above, below)

        11 booleans means only 2**11 = 2048 possible situations,
        which is small enough to store in a table (the Q-table).
        """
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food

        # Work out the cell in front, to the right, and to the left.
        step = DIRECTION_STEPS[self.direction]
        step_right = DIRECTION_STEPS[(self.direction + 1) % 4]
        step_left = DIRECTION_STEPS[(self.direction - 1) % 4]

        point_straight = (head_x + step[0], head_y + step[1])
        point_right = (head_x + step_right[0], head_y + step_right[1])
        point_left = (head_x + step_left[0], head_y + step_left[1])

        state = [
            self._is_danger(point_straight),
            self._is_danger(point_right),
            self._is_danger(point_left),
            self.direction == RIGHT,
            self.direction == DOWN,
            self.direction == LEFT,
            self.direction == UP,
            food_x < head_x,     # food is to the left of the head
            food_x > head_x,     # food is to the right of the head
            food_y < head_y,     # food is above the head
            food_y > head_y,     # food is below the head
        ]
        return state

    def step(self, action):
        """
        Make one move. Returns (new_state, reward, done).
        'done' is True when the game is over.
        """
        self.steps += 1

        # Turn first (if the action says so), then move one cell.
        if action == TURN_RIGHT:
            self.direction = (self.direction + 1) % 4
        elif action == TURN_LEFT:
            self.direction = (self.direction - 1) % 4
        # If action is STRAIGHT, the direction stays the same.

        head_x, head_y = self.snake[0]
        step_x, step_y = DIRECTION_STEPS[self.direction]
        new_head = (head_x + step_x, head_y + step_y)

        # Did we die? Check walls and body.
        # If we are not eating, the tail moves away, so it cannot kill us.
        eating = new_head == self.food
        body_that_kills = self.snake if eating else self.snake[:-1]
        hit_wall = not (0 <= new_head[0] < BOARD_SIZE and 0 <= new_head[1] < BOARD_SIZE)
        if hit_wall or new_head in body_that_kills or self.steps > MAX_STEPS:
            return self.get_state(), -10, True

        # Move: add the new head at the front.
        self.snake.insert(0, new_head)

        if eating:
            self.score += 1
            self.food = self._place_food()   # snake grows: tail stays
            reward = 10
        else:
            self.snake.pop()                  # remove tail: length unchanged
            reward = -0.1                     # small cost for every step

        return self.get_state(), reward, False


def state_to_index(state):
    """
    Turn the 11 booleans into one number from 0 to 2047.

    This is just binary counting: each boolean is one bit.
    Example: [True, False, True] -> binary 101 -> number 5.
    The number is used as the row in the Q-table.
    """
    index = 0
    for value in state:
        index = index * 2 + int(value)
    return index


# ----------------------------------------------------------------------
# Training (Q-learning)
# ----------------------------------------------------------------------
def train():
    """
    Train the snake and return (q_table, scores).

    The Q-table has one row per possible situation (2048 rows) and
    one column per action (3 columns). Q[state][action] is our current
    guess of "how much total future reward will I get if I take this
    action in this situation?" All guesses start at 0.
    """
    q_table = np.zeros((2 ** 11, 3))
    game = SnakeGame()
    scores = []
    epsilon = EPSILON_START

    for episode in range(EPISODES):
        state = game.reset()
        done = False

        while not done:
            state_index = state_to_index(state)

            # Epsilon-greedy choice:
            #  - with probability epsilon, explore (random move)
            #  - otherwise, exploit (best move according to the Q-table)
            # Early on epsilon is high, so the snake explores a lot.
            # Later it mostly uses what it has learned.
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                action = int(np.argmax(q_table[state_index]))

            next_state, reward, done = game.step(action)
            next_index = state_to_index(next_state)

            # The Q-learning update rule (the heart of this project):
            #
            #   new guess = old guess
            #               + learning_rate * (target - old guess)
            #
            # where target = reward + discount * (best value of next state).
            # In words: "what I just got, plus what the next situation
            # looks worth". If the game ended, there is no next situation,
            # so the target is just the final reward.
            old_value = q_table[state_index][action]
            if done:
                target = reward
            else:
                target = reward + DISCOUNT * np.max(q_table[next_index])
            q_table[state_index][action] = old_value + LEARNING_RATE * (target - old_value)

            state = next_state

        scores.append(game.score)

        # Explore a little less in the next game.
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        if (episode + 1) % 1000 == 0:
            recent = scores[-100:]
            print(f"Episode {episode + 1:5d} | avg score (last 100): {np.mean(recent):.2f} "
                  f"| best so far: {max(scores)} | epsilon: {epsilon:.3f}")

    return q_table, scores


def play_greedy_and_capture(q_table):
    """
    Play one game using only the learned Q-table (no random moves)
    and save snapshots of the board along the way for the figure.
    """
    game = SnakeGame()
    state = game.reset()
    snapshots = []

    def snapshot(label):
        # Copy the lists, because the game keeps changing after this.
        snapshots.append((label, list(game.snake), game.food, game.score))

    snapshot("Start")
    # Take a snapshot each time the score reaches one of these values,
    # so the pictures show the snake growing.
    wanted_scores = [3, 8]
    done = False
    while not done:
        action = int(np.argmax(q_table[state_to_index(state)]))
        state, reward, done = game.step(action)
        if wanted_scores and game.score >= wanted_scores[0] and not done:
            snapshot(f"Score {game.score}")
            wanted_scores.pop(0)

    snapshot(f"Game over (score {game.score})")
    return snapshots, game.score


# ----------------------------------------------------------------------
# Drawing the result
# ----------------------------------------------------------------------
def draw_board(ax, snake, food, title):
    """Draw one board snapshot: green snake, red food, light grid."""
    ax.set_xlim(0, BOARD_SIZE)
    ax.set_ylim(BOARD_SIZE, 0)       # y flipped so row 0 is at the top
    ax.set_xticks(range(BOARD_SIZE + 1))
    ax.set_yticks(range(BOARD_SIZE + 1))
    ax.tick_params(labelleft=False, labelbottom=False, length=0)
    ax.grid(color="#dddddd", linewidth=0.5)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)

    # Food first, then the snake body, then the head on top.
    ax.add_patch(Rectangle(food, 1, 1, facecolor="#e63946", edgecolor="white"))
    for i, (x, y) in enumerate(snake):
        # Head is dark green; the body gets lighter towards the tail.
        if i == 0:
            colour = "#1b4332"
        else:
            shade = 0.45 + 0.4 * (i / max(len(snake), 1))
            colour = (shade * 0.6, 0.75, shade * 0.6)
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=colour, edgecolor="white"))


def save_figure(scores, snapshots):
    """Save the learning curve + board snapshots as SVG and PNG."""
    # Moving average over 100 games: smooths out the luck of single games.
    window = 100
    moving_average = np.convolve(scores, np.ones(window) / window, mode="valid")

    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.2, 1], hspace=0.45, wspace=0.3)

    # Top row: the learning curve, spanning all 4 columns.
    ax = fig.add_subplot(grid[0, :])
    ax.plot(scores, color="#b7e4c7", linewidth=0.5, label="Score in each game")
    ax.plot(range(window - 1, len(scores)), moving_average,
            color="#1b4332", linewidth=2, label="Average of last 100 games")
    ax.set_xlabel("Game (episode)")
    ax.set_ylabel("Score (food eaten)")
    ax.set_title("Snake AI learning with Q-learning: score improves over 6000 games")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    # Bottom row: 4 snapshots from one greedy game after training.
    for i, (label, snake, food, score) in enumerate(snapshots[:4]):
        ax_board = fig.add_subplot(grid[1, i])
        draw_board(ax_board, snake, food, label)

    # Save next to this script, no matter where it is run from.
    script_folder = os.path.dirname(os.path.abspath(__file__))
    assets_folder = os.path.join(script_folder, "assets")
    os.makedirs(assets_folder, exist_ok=True)
    fig.savefig(os.path.join(assets_folder, "output.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(assets_folder, "output.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved assets/output.svg and assets/output.png")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Training snake on a {BOARD_SIZE}x{BOARD_SIZE} board for {EPISODES} games...")
    q_table, scores = train()

    first_100 = np.mean(scores[:100])
    last_100 = np.mean(scores[-100:])
    print()
    print(f"Average score, first 100 games : {first_100:.2f}")
    print(f"Average score, last 100 games  : {last_100:.2f}")
    print(f"Best score in any game         : {max(scores)}")

    snapshots, greedy_score = play_greedy_and_capture(q_table)
    print(f"Score in one greedy game after training: {greedy_score}")

    save_figure(scores, snapshots)
