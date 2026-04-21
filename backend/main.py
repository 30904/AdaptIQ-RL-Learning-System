"""
AdaptIQ Backend — FastAPI
Serves the RL recommendation agent via REST API.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import numpy as np
import random
import torch
import json
import uuid
from datetime import datetime
from agent import DoubleDQNAgent

agent = DoubleDQNAgent()
agent.load("dqn_adaptiq.pt")   # make sure file is in backend folder
agent.epsilon = 0.0
agent.load("adaptiq/models/dqn_adaptiq.pt")

app = FastAPI(title="AdaptIQ API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- In-memory session store (replace with Redis in production) ----
sessions: Dict[str, dict] = {}
students: Dict[str, dict] = {}

ACTIONS = {
    0: {"label": "Easier Content", "icon": "⬇️", "color": "#ff6e40"},
    1: {"label": "Same Difficulty", "icon": "➡️", "color": "#ffd740"},
    2: {"label": "Harder Content", "icon": "⬆️", "color": "#7c4dff"},
    3: {"label": "Revision / Practice", "icon": "🔄", "color": "#00bcd4"},
    4: {"label": "New Sub-Topic", "icon": "🆕", "color": "#00e676"},
}

TOPICS = [
    "Algebra Basics", "Linear Equations", "Quadratic Functions",
    "Trigonometry", "Calculus Intro", "Statistics",
    "Probability", "Geometry", "Data Analysis", "Discrete Math"
]

CONTENT_POOL = {
    0: [  # Easier
        {"title": "Introduction Video", "type": "video", "duration": "8 min", "difficulty": "Beginner"},
        {"title": "Worked Examples", "type": "reading", "duration": "10 min", "difficulty": "Beginner"},
    ],
    1: [  # Same
        {"title": "Practice Quiz (Medium)", "type": "quiz", "duration": "12 min", "difficulty": "Intermediate"},
        {"title": "Interactive Exercise", "type": "interactive", "duration": "15 min", "difficulty": "Intermediate"},
    ],
    2: [  # Harder
        {"title": "Advanced Problem Set", "type": "quiz", "duration": "20 min", "difficulty": "Advanced"},
        {"title": "Challenge Problems", "type": "interactive", "duration": "25 min", "difficulty": "Advanced"},
    ],
    3: [  # Revision
        {"title": "Concept Review", "type": "reading", "duration": "10 min", "difficulty": "Review"},
        {"title": "Flashcard Practice", "type": "interactive", "duration": "8 min", "difficulty": "Review"},
    ],
    4: [  # New topic
        {"title": "New Topic Intro", "type": "video", "duration": "12 min", "difficulty": "Intermediate"},
        {"title": "Topic Overview", "type": "reading", "duration": "15 min", "difficulty": "Intermediate"},
    ],
}


# ---- Pydantic Models ----
class StudentCreate(BaseModel):
    name: str
    ability: float = 0.5      # 0-1
    prior_knowledge: float = 0.2
    selected_topic: str = "Algebra Basics"

class SessionStart(BaseModel):
    student_id: str
    topic: str

class InteractionRequest(BaseModel):
    session_id: str
    score: float       # 0-1 (quiz result)
    time_spent: int    # seconds
    hints_used: int = 0
    completed: bool = True

class StudentResponse(BaseModel):
    score: float
    correct: bool
    engagement: float


# ---- Simulated RL Agent (rule-based fallback if model not loaded) ----
class SimpleRLAgent:
    """
    Simplified policy approximation — in production, load the PyTorch DQN model.
    This rule-based approximation mimics the learned DQN policy for demo purposes.
    """
    def select_action(self, state: np.ndarray) -> int:
        mastery = state[3]
        avg_score = state[0]
        frustration = state[9]
        boredom = state[10]
        
        if frustration > 0.6 or avg_score < 0.3:
            return 0  # Easier
        elif mastery > 0.85 and avg_score > 0.8:
            return 4  # New topic
        elif mastery > 0.7 and avg_score > 0.7:
            return 2  # Harder
        elif boredom > 0.5:
            return 2  # Harder to fight boredom
        elif avg_score < 0.5:
            return 3  # Revision
        else:
            return 1  # Same

agent = SimpleRLAgent()


# ---- BKT Update ----
def bkt_update(p_L: float, correct: int, p_T=0.09, p_S=0.1, p_G=0.2) -> float:
    if correct:
        p_obs_given_L = 1 - p_S
        p_obs_given_nL = p_G
    else:
        p_obs_given_L = p_S
        p_obs_given_nL = 1 - p_G
    
    p_obs = p_L * p_obs_given_L + (1 - p_L) * p_obs_given_nL
    p_L_post = (p_L * p_obs_given_L) / max(p_obs, 1e-9)
    p_L_new = p_L_post + (1 - p_L_post) * p_T
    return float(np.clip(p_L_new, 0.0, 1.0))


def build_state(session: dict) -> np.ndarray:
    history = session.get("score_history", [])
    avg_score = float(np.mean(history[-5:])) if history else 0.3
    score_trend = float((history[-1] - history[-2] + 1) / 2.0) if len(history) >= 2 else 0.5
    
    return np.array([
        avg_score,
        score_trend,
        session.get("difficulty", 1) / 4.0,
        session.get("mastery", 0.2),
        min(session.get("avg_time", 300) / 600.0, 1.0),
        min(session.get("total_hints", 0) / 10.0, 1.0),
        min(session.get("retries", 0) / 5.0, 1.0),
        min(session.get("streak", 0) / 10.0, 1.0),
        min(session.get("steps", 0) / 20.0, 1.0),
        session.get("frustration", 0.0),
        session.get("boredom", 0.0),
        session.get("prior_knowledge", 0.2),
        0.09,
        0.5,
        0.5,
    ], dtype=np.float32)


# ---- Routes ----

@app.get("/")
def root():
    return {"message": "AdaptIQ RL Recommendation API", "version": "1.0.0"}


@app.post("/student/create")
def create_student(data: StudentCreate):
    student_id = str(uuid.uuid4())[:8]
    students[student_id] = {
        "id": student_id,
        "name": data.name,
        "ability": data.ability,
        "prior_knowledge": data.prior_knowledge,
        "selected_topic": data.selected_topic,
        "mastery": data.prior_knowledge,
        "total_sessions": 0,
        "score_history": [],
        "created_at": datetime.now().isoformat(),
    }
    return {"student_id": student_id, "student": students[student_id]}


@app.get("/student/{student_id}")
def get_student(student_id: str):
    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")
    return students[student_id]


@app.post("/session/start")
def start_session(data: SessionStart):
    if data.student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")
    
    student = students[data.student_id]
    session_id = str(uuid.uuid4())[:8]
    
    sessions[session_id] = {
        "id": session_id,
        "student_id": data.student_id,
        "topic": data.topic,
        "steps": 0,
        "score_history": [],
        "mastery": student.get("mastery", student["prior_knowledge"]),
        "prior_knowledge": student["prior_knowledge"],
        "difficulty": 1,
        "frustration": 0.0,
        "boredom": 0.0,
        "streak": 0,
        "total_hints": 0,
        "avg_time": 300,
        "started_at": datetime.now().isoformat(),
        "actions_taken": [],
        "rewards": [],
    }
    
    # Get first recommendation
    state = build_state(sessions[session_id])
    action = agent.select_action(state)
    content = random.choice(CONTENT_POOL[action])
    
    return {
        "session_id": session_id,
        "first_content": content,
        "action": ACTIONS[action],
        "action_id": action,
        "mastery": sessions[session_id]["mastery"],
        "difficulty": sessions[session_id]["difficulty"],
    }


@app.post("/session/interact")
def interact(data: InteractionRequest):
    if data.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = sessions[data.session_id]
    session["steps"] += 1
    session["score_history"].append(data.score)
    session["total_hints"] += data.hints_used
    session["avg_time"] = (session["avg_time"] + data.time_spent) / 2
    
    # Update BKT mastery
    correct = int(data.score >= 0.6)
    new_mastery = bkt_update(session["mastery"], correct)
    session["mastery"] = new_mastery
    
    # Update frustration / boredom
    if not correct:
        session["frustration"] = min(1.0, session["frustration"] + 0.2)
        session["streak"] = 0
    else:
        session["frustration"] = max(0.0, session["frustration"] - 0.1)
        session["streak"] = session.get("streak", 0) + 1
    
    if data.score > 0.85:
        session["boredom"] = min(1.0, session.get("boredom", 0) + 0.1)
    else:
        session["boredom"] = max(0.0, session.get("boredom", 0) - 0.05)
    
    # RL agent selects next action
    state = build_state(session)
    action = agent.select_action(state)
    content = random.choice(CONTENT_POOL[action])
    
    # Track action
    session["actions_taken"].append(action)
    
    # Update difficulty
    delta = {0: -1, 1: 0, 2: 1, 3: 0, 4: 1}
    session["difficulty"] = int(np.clip(session["difficulty"] + delta[action], 0, 4))
    
    # Update student record
    student = students[session["student_id"]]
    student["mastery"] = new_mastery
    student["score_history"].append(data.score)
    
    mastered = new_mastery >= 0.95
    
    return {
        "next_content": content,
        "action": ACTIONS[action],
        "action_id": action,
        "mastery": new_mastery,
        "frustration": session["frustration"],
        "boredom": session["boredom"],
        "streak": session["streak"],
        "mastered": mastered,
        "steps": session["steps"],
        "why": _explain_action(action, state),
    }


def _explain_action(action: int, state: np.ndarray) -> str:
    """Simple explainability: why did the agent choose this action?"""
    mastery = state[3]
    avg_score = state[0]
    frustration = state[9]
    
    explanations = {
        0: f"Your recent score ({avg_score:.0%}) and frustration level suggest easier content will build confidence.",
        1: f"You're performing consistently ({avg_score:.0%}). Staying at the same level to solidify understanding.",
        2: f"With mastery at {mastery:.0%} and strong scores, you're ready for a challenge!",
        3: f"A quick revision will help reinforce the concepts before moving forward.",
        4: f"You've mastered this sub-topic ({mastery:.0%})! Time to explore something new.",
    }
    return explanations[action]


@app.get("/session/{session_id}/summary")
def session_summary(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    session = sessions[session_id]
    
    scores = session["score_history"]
    actions = session["actions_taken"]
    action_counts = {ACTIONS[i]["label"]: actions.count(i) for i in range(5)}
    
    return {
        "session_id": session_id,
        "topic": session["topic"],
        "total_steps": session["steps"],
        "final_mastery": session["mastery"],
        "avg_score": float(np.mean(scores)) if scores else 0,
        "score_trend": scores,
        "action_distribution": action_counts,
        "final_difficulty": session["difficulty"],
        "frustration": session["frustration"],
    }


@app.get("/student/{student_id}/analytics")
def get_analytics(student_id: str):
    if student_id not in students:
        raise HTTPException(status_code=404, detail="Student not found")
    
    student = students[student_id]
    
    # Find all sessions for this student
    student_sessions = [s for s in sessions.values() if s["student_id"] == student_id]
    
    return {
        "student": student,
        "total_sessions": len(student_sessions),
        "current_mastery": student.get("mastery", student["prior_knowledge"]),
        "score_history": student.get("score_history", []),
        "sessions": [
            {
                "id": s["id"],
                "topic": s["topic"],
                "steps": s["steps"],
                "mastery": s["mastery"],
            }
            for s in student_sessions
        ],
    }


@app.get("/topics")
def get_topics():
    return {"topics": TOPICS}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
