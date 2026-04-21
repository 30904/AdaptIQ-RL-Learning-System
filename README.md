# AdaptIQ — RL-Powered Adaptive Learning System

> An advanced Reinforcement Learning project implementing a personalized online learning recommendation system using Double DQN, Bayesian Knowledge Tracing, and a full-stack web interface.

---

## 🏗 Project Structure

```
adaptiq/
├── notebooks/
│   ├── 01_student_env_and_simulation.ipynb   ← BKT + Gym environment + student archetypes
│   ├── 02_dqn_training.ipynb                 ← Dueling Double DQN + PER training
│   └── 03_evaluation_and_explainability.ipynb ← Benchmarks + policy viz + saliency
├── backend/
│   ├── main.py                               ← FastAPI REST API
│   └── Dockerfile                            ← Docker image for backend
├── frontend/
│   └── index.html                            ← Full interactive UI (zero build step)
├── models/                                   ← Saved .pt checkpoints + output plots
├── data/                                     ← Dataset files (if using real data)
├── docker-compose.yml                        ← One-command full stack launch
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start (VS Code)

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run the Notebooks (in order)
Open each notebook in VS Code (with Jupyter extension) or via browser:
```bash
jupyter notebook notebooks/
```

| Notebook | What it does | Est. time |
|----------|-------------|-----------|
| `01_student_env_and_simulation.ipynb` | Builds BKT model + Gym environment, visualizes student archetypes | 1–2 min |
| `02_dqn_training.ipynb` | Trains the Dueling Double DQN agent (500 episodes) | 5–10 min (CPU) |
| `03_evaluation_and_explainability.ipynb` | Benchmarks + policy grid + saliency maps | 2–3 min |

> After notebook 02 finishes, a file `models/dqn_adaptiq.pt` will be saved. Notebook 03 loads this file.

### Step 3 — Start the Backend API
```bash
cd backend
uvicorn main:app --reload --port 8000
```
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/

### Step 4 — Open the Frontend
Just open `frontend/index.html` directly in your browser — no build step required.

> The frontend runs standalone (simulates the RL agent in JavaScript).  
> To connect it to the real FastAPI backend, change `API_BASE` at the top of the JS in `index.html` to `http://localhost:8000`.

---

## 🐳 Docker (Full Stack)

```bash
# Build and launch everything (backend + frontend)
docker-compose up --build

# Frontend → http://localhost:3000
# Backend  → http://localhost:8000
# API docs → http://localhost:8000/docs
```

---

## 🧠 Technical Architecture

### Reinforcement Learning Setup

| Component | Details |
|-----------|---------|
| **Algorithm** | Double DQN with Dueling Network |
| **State space** | 15 continuous features ∈ [0,1] |
| **Action space** | 5 discrete content recommendations |
| **Reward** | Shaped: ΔScore + Engagement − Frustration − Boredom |
| **Replay** | Prioritized Experience Replay (α=0.6, β=0.4→1.0) |
| **Network** | 15→256→128 shared → Value stream + Advantage stream |
| **Optimizer** | Adam (lr=3e-4), Huber loss, gradient clipping (max norm=10) |
| **Target update** | Soft update (τ=0.005) every step |
| **Exploration** | ε-greedy: 1.0 → 0.05 over training |

### Student Environment
- **OpenAI Gymnasium** interface for RL compatibility
- **Bayesian Knowledge Tracing (BKT)** for latent knowledge estimation
- 4 student archetypes: High Achiever, Average, Struggling Learner, Fast Learner
- Engagement modeled via Csikszentmihalyi's **Flow Theory**

### Backend (FastAPI)
| Endpoint | Description |
|----------|-------------|
| `POST /student/create` | Register a new student profile |
| `POST /session/start` | Begin a learning session |
| `POST /session/interact` | Submit quiz result, receive next content + explainability |
| `GET /session/{id}/summary` | Full session analytics |
| `GET /student/{id}/analytics` | Student dashboard data |

---

## 📊 Expected Results After Training

| Metric | DQN | Random Baseline |
|--------|-----|----------------|
| Avg Mastery (BKT) | ~0.55–0.70 | ~0.35–0.45 |
| Dropout Rate | ~0.05–0.10 | ~0.20–0.30 |
| Avg Episode Reward | Higher | Baseline |

---

## 🔬 Key Research Concepts Demonstrated

1. **Markov Decision Process (MDP)** formulation of adaptive education
2. **Bayesian Knowledge Tracing** (Corbett & Anderson, 1994) for latent knowledge
3. **Dueling Network Architecture** (Wang et al., 2016)
4. **Prioritized Experience Replay** (Schaul et al., 2015)
5. **Shaped Reward Design** balancing performance, engagement, and flow
6. **Flow Theory** (Csikszentmihalyi, 1990) in reward engineering
7. **Explainability** via gradient-based input saliency maps
8. **Multi-agent baseline comparison** (Random, Fixed, Thompson Sampling)

---

## 📚 References

- Mnih et al. (2015) — Human-level control through deep RL (Nature)
- Wang et al. (2016) — Dueling Network Architectures for Deep RL (ICML)
- Schaul et al. (2015) — Prioritized Experience Replay (ICLR)
- Corbett & Anderson (1994) — Knowledge Tracing: BKT
- Csikszentmihalyi (1990) — Flow: The Psychology of Optimal Experience
- Piech et al. (2015) — Deep Knowledge Tracing (NeurIPS)
