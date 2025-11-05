import torch.optim, torch.nn.functional

class QTrainer:
    def __init__(self, neural_network, learning_rate, gamma):
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.neural_network = neural_network
        """Optimizer for the neural network."""
        self.optimizer = torch.optim.Adam(neural_network.parameters(), lr=self.learning_rate)
        self.mse = torch.nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        """Convert data to tensors, so they can be fed into the neural network."""
        state = torch.tensor(state, dtype=torch.float)
        next_state = torch.tensor(next_state, dtype=torch.float)
        action = torch.tensor(action, dtype=torch.long)
        reward = torch.tensor(reward, dtype=torch.float)

        """Handling the batch of states and actions"""
        if len(state.shape) == 1:
            state = torch.unsqueeze(state, 0)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done,)


        """Get the neural network current predictions for the current states"""
        predict = self.neural_network(state)
        """Get the target predictions for each next state"""
        target = predict.clone()

        for each_index in range(len(done)):
            q_new = reward[each_index]
            """If the game didn't end, get the predicted reward for the next state from the neural network"""
            if not done[each_index]:
                q_new = reward[each_index] + self.gamma * torch.max(self.neural_network(next_state[each_index]))

            """Update only the Q-value for the action that was actually taken"""
            chosen_action_idx = torch.argmax(action[each_index]).item()
            target[each_index][chosen_action_idx] = q_new

        """Calculate how wrong the neural network predictions were"""
        self.optimizer.zero_grad()
        """Compare the target predictions with the current predictions, and calculate the loss (how wrong the predictions were)"""
        loss = self.mse(target, predict)
        loss.backward()
        self.optimizer.step()