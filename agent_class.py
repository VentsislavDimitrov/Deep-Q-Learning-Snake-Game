"""deque is a list-like container with fast appending and pops on either end."""
from collections import deque
from neural_network_class import NeuralNetwork
from q_trainer import QTrainer
from environment import SnakeGame, Direction, point
import torch, random, numpy


class Agent:
    """
    When class is run, it adds brain (neural network),
    memory to store experiences and trainer to train the brain
    and settings of how the agent will act.
    """
    def __init__(self):
        self.number_of_games_played = 0
        """Controlling how often the agent makes random moves."""
        self.epsilon = 0
        self.max_memory = deque(maxlen=100_000)

        """The neural network used to predict actions."""
        self.neural_network = NeuralNetwork(input_size=11,
                                            hidden_size=256,
                                            output_size=3)
        """The AI trainer used to train the neural network."""
        self.q_trainer = QTrainer(self.neural_network,
                                  learning_rate=0.001,
                                  gamma=0.9)




    def remember(self, state, action, reward, next_state, done):
        """
        appends a new experience to memory
        (will pop left if memory is full)
        """
        self.max_memory.append((state, action, reward, next_state, done))

    def train_short_memory(self,state, action, reward, next_state, done):
        self.q_trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self):
        """
        Sample a random batch of experiences from memory
        if maximum memory is reached, sample a random batch of experiences from memory
        otherwise sample the entire memory
        """
        if len(self.max_memory) > 1000: sample = random.sample(self.max_memory, 1000)
        else: sample = self.max_memory
        states, actions, rewards, next_states, dones = zip(*sample)
        self.q_trainer.train_step(states, actions, rewards, next_states, dones)







    def get_state(self, game=SnakeGame()):

        snake_head = game.snake[0]
        """Defines 4 sensors around the snake head to look for danger"""
        point_left = point(snake_head.x - 20, snake_head.y)
        point_right = point(snake_head.x + 20, snake_head.y)
        point_up = point(snake_head.x, snake_head.y - 20)
        point_down = point(snake_head.x, snake_head.y + 20)

        direction_right = game.direction == Direction.right_side
        direction_left = game.direction == Direction.left_side
        direction_up = game.direction == Direction.up_side
        direction_down = game.direction == Direction.down_side

        """This returns 11 elements game state array: example [0,1,0,0,1,0,0,1,0,0,1]"""
                  # Is there a collision if the snake continues in its current direction?
        states = [(direction_right and game.is_collision(point_right)) or
                  (direction_left and game.is_collision(point_left)) or
                  (direction_up and game.is_collision(point_up)) or
                  (direction_down and game.is_collision(point_down)),

                  # Is there a collision if the snake turns right from its current direction?
                  (direction_right and game.is_collision(point_up)) or
                  (direction_left and game.is_collision(point_down)) or
                  (direction_up and game.is_collision(point_left)) or
                  (direction_down and game.is_collision(point_right)),

                  # Is there a collision if the snake turns left from its current direction?
                  (direction_right and game.is_collision(point_left)) or
                  (direction_left and game.is_collision(point_right)) or
                  (direction_up and game.is_collision(point_down)) or
                  (direction_down and game.is_collision(point_up)),

                  # Move direction
                  direction_right,
                  direction_left,
                  direction_up,
                  direction_down,

                  # Food location
                  game.food.x < snake_head.x,
                  game.food.x > snake_head.x,
                  game.food.y < snake_head.y,
                  game.food.y > snake_head.y]

        return numpy.array(states, dtype=int)


    def get_action(self, state):
        """
        We need to balance trying new things (exploration) with using what we've learned (exploitation).
        'Epsilon' controls how often we explore. It decreases as the AI plays more games.
        """
        self.epsilon = 80 - self.number_of_games_played

        """
        The AI has 3 possible actions: left, right, or straight
        [1, 0, 0] = right
        [0, 1, 0] = left
        [0, 0, 1] = straight
        """
        final_move = [0, 0, 0]

        """If random number is less than epsilon, choose a random action."""
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            """Convert the game state into a format our neural network (brain) understands"""
            state_0 = torch.tensor(state, dtype=torch.float)
            """Asks our neural network to choose the best action based on the game state."""
            prediction = self.neural_network(state_0)
            """Gets the index of the highest value, which corresponds to the best action."""
            move = torch.argmax(prediction).item()
            """Sets the final move to the action the neural network chose."""
            final_move[move] = 1

        return final_move