import torch, torch.nn, torch.optim, torch.nn.functional, os

"""Build the brain of the AI"""
class NeuralNetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        """Creating the layers of the neural network"""
        self.linear_1 = torch.nn.Linear(input_size, hidden_size)
        self.linear_2 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, game_state):
        """Forward propagation of the neural network."""
        x = self.linear_1(game_state)                   # Flow of data trough the first layer
        """
        Apply ReLU. This is like an "on/off switch" for the values.
        It helps the network learn more complex patterns than just straight lines.
        """
        x = torch.nn.functional.relu(x)
        """Result of the first layer is the input for the second layer."""
        x = self.linear_2(x)
        return x

    def save(self, file_path: str = './neural_network',
                   file_name: str = 'neural_network.pth'):
        """Save the neural network to a file."""
        if not os.path.exists(file_path):
            os.makedirs(file_path)
        file_name = os.path.join(file_path, file_name)
        torch.save(self.state_dict(), file_name)
