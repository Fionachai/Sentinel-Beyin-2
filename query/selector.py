import random
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sentence_transformers import SentenceTransformer

# ----------------------------- 
# Step 1: Mock dataset (You can replace this with real labeled data)
# ----------------------------- 
# Each item is (query, correct_model_index)
mock_queries = [
    ("What is the best treatment for diabetes?", 0),  # RAG + Claude (medical)
    ("How can I teach my 5-year-old to read?", 1),    # TinyLLaMA (education)
    ("What is the capital of France?", 2),            # Claude (general)
    ("Tell me about symptoms of pneumonia", 0),
    ("What activities help toddlers learn?", 1),
    ("How to fix a car engine?", 2),
]

# ----------------------------- 
# Step 2: Embedding model
# ----------------------------- 
encoder = SentenceTransformer('all-MiniLM-L6-v2')

# ----------------------------- 
# Step 3: Gym Environment
# ----------------------------- 
class ModelSelectorEnv(gym.Env):
    def __init__(self, dataset):
        super(ModelSelectorEnv, self).__init__()
        self.dataset = dataset
        self.query = None
        self.label = None
        # Observation: query embedding (384 dimensions from MiniLM)
        self.observation_space = gym.spaces.Box(low=-1, high=1, shape=(384,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)  # 3 models to choose from
    
    def reset(self, seed=None, options=None):
        # Reset the environment to an initial state
        super().reset(seed=seed)  # Properly handle random seed
        self.query, self.label = random.choice(self.dataset)
        state = encoder.encode(self.query)
        return state.astype(np.float32), {}  # Return state and empty info dict
    
    def step(self, action):
        # Reward is +1 for correct model choice, else -1
        reward = 1 if action == self.label else -1
        terminated = True  # One step per query
        truncated = False  # Not truncated
        info = {}  # Empty info dict
        state = encoder.encode(self.query).astype(np.float32)
        return state, reward, terminated, truncated, info

# ----------------------------- 
# Step 4: Wrap environment and train PPO
# ----------------------------- 
def train_agent():
    env = DummyVecEnv([lambda: ModelSelectorEnv(mock_queries)])
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10000)
    model.save("model_selector_agent")
    return model

# ----------------------------- 
# Step 5: Inference function
# ----------------------------- 
def route_query(query, model):
    state = encoder.encode(query).astype(np.float32)
    action, _ = model.predict(state, deterministic=True)
    # Convert NumPy array to Python integer
    action_index = int(action)
    model_names = {
        0: "RAG + Claude (medical)",
        1: "TinyLLaMA (education)",
        2: "Claude (general)"
    }
    return model_names[action_index]
# ----------------------------- 
# Run everything
# ----------------------------- 
if __name__ == "__main__":
    print("Training RL agent...")
    trained_model = train_agent()
    
    test_queries = [
        "How do kids learn to write letters?",
        "What are the symptoms of asthma?",
        "Who was the first president of the US?"
    ]
    
    print("\nModel routing results:")
    for q in test_queries:
        selected = route_query(q, trained_model)
        print(f"Query: {q}\nSelected Model: {selected}\n")
