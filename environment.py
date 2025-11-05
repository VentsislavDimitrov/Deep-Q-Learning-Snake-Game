import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy

"""CREATING DIRECTIONS AND ENVIRONMENT FOR THE GAME"""
pygame.init()
font = pygame.font.SysFont('arial', 25)
point = namedtuple("Point", "x y")
class Direction(Enum):
    right_side, left_side, up_side, down_side = range(1, 5)

class Colors:
    white = (255, 255, 255)
    black = (0, 0, 0)
    red = (255, 0, 0)
    light_blue = (0, 100, 255)
    blue = (0, 0, 255)

block_size = 20
speed = 40
class SnakeGame:

    def __init__(self,):
        # init display
        self.display = pygame.display.set_mode((640, 480))
        pygame.display.set_caption('Snake')
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        # init game state
        self.direction = Direction.up_side

        """The very front of the snake, starting in the center of the screen."""
        self.head = point(640 / 2, 480 / 2)
        self.snake = [self.head,
                      point(self.head.x - block_size, self.head.y),
                      point(self.head.x - (2 * block_size), self.head.y)]

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        """Randomly place the food at a new location."""
        x = random.randint(0, (640 - block_size) // block_size) * block_size
        y = random.randint(0, (480 - block_size) // block_size) * block_size
        """Create a new food point at the given location."""
        self.food = point(x, y)
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        self.frame_iteration += 1
        # 1. collect user input
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # 2. move
        self._move(action)  # update the head
        self.snake.insert(0, self.head)

        # 3. check if game over
        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        # 4. place new food or just move
        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()

        # 5. update ui and clock
        self._update_ui()
        self.clock.tick(speed)
        # 6. return game over and score
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # hits boundary
        if pt.x > 640 - block_size or pt.x < 0 or pt.y > 480 - block_size or pt.y < 0:
            return True
        # hits itself
        if pt in self.snake[1:]:
            return True

        return False

    def _update_ui(self):
        self.display.fill(Colors.black)

        for pt in self.snake:
            pygame.draw.rect(self.display, Colors.blue, pygame.Rect(pt.x, pt.y, block_size, block_size))
            pygame.draw.rect(self.display, Colors.light_blue, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))

        pygame.draw.rect(self.display, Colors.red, pygame.Rect(self.food.x, self.food.y, block_size, block_size))

        text = font.render("Score: " + str(self.score), True, Colors.white)
        self.display.blit(text, [0, 0])
        pygame.display.flip()

    def _move(self, action):
        """Ac"""
        clock_wise = [Direction.right_side, Direction.down_side, Direction.left_side, Direction.up_side]
        idx = clock_wise.index(self.direction)

        if numpy.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]  # no change
        elif numpy.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]  # right turn r -> d -> l -> u
        else:  # [0, 0, 1]
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]  # left turn r -> u -> l -> d

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.right_side:
            x += block_size
        elif self.direction == Direction.left_side:
            x -= block_size
        elif self.direction == Direction.down_side:
            y += block_size
        elif self.direction == Direction.up_side:
            y -= block_size

        self.head = point(x, y)