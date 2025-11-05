
from agent_class import Agent
from environment import SnakeGame
from plot import plot

class TrainAgent:
    def __init__(self):
        self.game = SnakeGame()
        self.agent = Agent()

        """Lists that will store scores and average scores from the last 100 games."""
        self.plot_scores_list = []
        self.plot_mean_scores = []

        self.total_score = 0
        self.record = 0

    def train_loop(self):
        while True:
            current_state = self.agent.get_state()
            next_move = self.agent.get_action(current_state)
            reward, done, score = self.game.play_step(next_move)


            next_state = self.agent.get_state()

            self.agent.train_short_memory(current_state, next_move, reward, next_state, done)
            self.agent.remember(current_state, next_move, reward, next_state, done)

            if done:
                self.game.reset()
                self.agent.number_of_games_played += 1
                self.agent.train_long_memory()

                if score > self.record:
                    self.record = score
                    self.agent.neural_network.save()


            self.plot_scores_list.append(score)
            self.total_score += score

            if self.agent.number_of_games_played > 0:
                mean_score = self.total_score / self.agent.number_of_games_played
            else:
                 mean_score = 0
            self.plot_mean_scores.append(mean_score)
            plot(self.plot_scores_list, self.plot_mean_scores)

