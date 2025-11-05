This project implements an AI agent that learns to play the classic Snake game using Deep Q-Learning, a reinforcement learning technique. The agent uses a neural network to make decisions and improves its performance through training.

Features
Deep Q-Learning: Uses a neural network to approximate Q-values
Experience Replay: Stores and samples from past experiences for stable training
Exploration vs Exploitation: Implements epsilon-greedy policy for balanced learning
Visualization: Real-time plotting of training progress and scores
Model Persistence: Saves the best-performing neural network model

Requirements
Python 3.7+
Pygame
PyTorch
NumPy
Matplotlib

Installation
Clone the repository:


Install required dependencies:
pip install pygame torch numpy matplotlib
Usage
Training the AI
Run the training process:
python main.py


The AI will start learning to play Snake. You'll see:
The game window showing the AI playing
A plot showing the training progress (scores and average scores)
The model will automatically save when it achieves a new high score
