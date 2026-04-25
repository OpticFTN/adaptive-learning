from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROFILE_VERSION = 1
DEFAULT_PROFILE_PATH = "student_profile.json"


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def logistic(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def normalize_skill_name(question: dict[str, Any]) -> str:
    return str(question.get("categorie") or "General")


def normalize_difficulty(question: dict[str, Any], default: float = 0.5) -> float:
    raw = question.get("difficulty", default)
    try:
        return clamp(float(raw))
    except (TypeError, ValueError):
        return default


def question_id(question: dict[str, Any]) -> str:
    explicit_id = question.get("id")
    if explicit_id:
        return str(explicit_id)

    payload = {
        "categorie": question.get("categorie"),
        "niveau": question.get("niveau"),
        "difficulty": normalize_difficulty(question),
        "question": question.get("question"),
        "options": question.get("options", []),
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


@dataclass
class SkillState:
    score: float = 0.5
    confidence: float = 0.15
    attempts: int = 0
    correct: int = 0
    streak: int = 0
    last_difficulty: float | None = None
    last_seen_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "confidence": self.confidence,
            "attempts": self.attempts,
            "correct": self.correct,
            "streak": self.streak,
            "last_difficulty": self.last_difficulty,
            "last_seen_step": self.last_seen_step,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillState":
        return cls(
            score=clamp(float(data.get("score", 0.5))),
            confidence=clamp(float(data.get("confidence", 0.15))),
            attempts=max(0, int(data.get("attempts", 0))),
            correct=max(0, int(data.get("correct", 0))),
            streak=int(data.get("streak", 0)),
            last_difficulty=data.get("last_difficulty"),
            last_seen_step=data.get("last_seen_step"),
        )


@dataclass
class ReviewItem:
    question_id: str
    skill: str
    difficulty: float
    due_step: int
    priority: float = 1.0
    errors: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "skill": self.skill,
            "difficulty": self.difficulty,
            "due_step": self.due_step,
            "priority": self.priority,
            "errors": self.errors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReviewItem":
        return cls(
            question_id=str(data["question_id"]),
            skill=str(data["skill"]),
            difficulty=clamp(float(data.get("difficulty", 0.5))),
            due_step=max(0, int(data.get("due_step", 0))),
            priority=max(0.1, float(data.get("priority", 1.0))),
            errors=max(1, int(data.get("errors", 1))),
        )


@dataclass
class ResponseRecord:
    step: int
    question_id: str
    skill: str
    difficulty: float
    correct: bool
    predicted_success: float
    score_before: float
    score_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "question_id": self.question_id,
            "skill": self.skill,
            "difficulty": self.difficulty,
            "correct": self.correct,
            "predicted_success": self.predicted_success,
            "score_before": self.score_before,
            "score_after": self.score_after,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResponseRecord":
        return cls(
            step=max(0, int(data.get("step", 0))),
            question_id=str(data.get("question_id", "")),
            skill=str(data.get("skill", "General")),
            difficulty=clamp(float(data.get("difficulty", 0.5))),
            correct=bool(data.get("correct", False)),
            predicted_success=clamp(float(data.get("predicted_success", 0.5))),
            score_before=clamp(float(data.get("score_before", 0.5))),
            score_after=clamp(float(data.get("score_after", 0.5))),
        )


class StudentModel:
    """
    Modele eleve persistant par competence.

    - `score` represente le niveau estime de la competence, entre 0 et 1.
    - `confidence` represente la stabilite de l'estimation, entre 0 et 1.
    - `review_queue` permet de reposer, avec retard, les questions mal reussies.
    """

    def __init__(
        self,
        profile_path: str | Path = DEFAULT_PROFILE_PATH,
        student_id: str = "default",
        default_score: float = 0.5,
        auto_load: bool = True,
        auto_save: bool = True,
        random_seed: int | None = None,
        max_history: int = 500,
    ) -> None:
        self.profile_path = Path(profile_path)
        self.student_id = student_id
        self.default_score = clamp(default_score)
        self.auto_save = auto_save
        self.max_history = max_history
        self.random = random.Random(random_seed)

        self.skills: dict[str, SkillState] = {}
        self.history: list[ResponseRecord] = []
        self.review_queue: dict[str, ReviewItem] = {}
        self.global_step = 0
        self.session_answers = 0

        if auto_load and self.profile_path.exists():
            self.load()

    def get_skill_state(self, skill: str) -> SkillState:
        if skill not in self.skills:
            self.skills[skill] = SkillState(score=self.default_score)
        return self.skills[skill]

    def get_skill_score(self, skill: str) -> float:
        return self.get_skill_state(skill).score

    def get_fatigue(self) -> float:
        # Bonus pedagogique: la progression ralentit legerement dans les longues sessions.
        return clamp(self.session_answers * 0.02, 0.0, 0.35)

    def reset_session(self) -> None:
        self.session_answers = 0

    def predict_success(self, skill: str, difficulty: float) -> float:
        state = self.get_skill_state(skill)
        # Plus la confiance est haute, plus le modele est "tranchant".
        slope = 5.0 + 4.0 * state.confidence
        return logistic((state.score - difficulty) * slope)

    def target_difficulty(self, skill: str) -> float:
        state = self.get_skill_state(skill)
        # Le systeme vise surtout la zone proximale, legerement vers le haut si la confiance est bonne.
        stretch = 0.04 + 0.06 * state.confidence
        return clamp(state.score + stretch)

    def due_reviews(self) -> list[ReviewItem]:
        return [item for item in self.review_queue.values() if item.due_step <= self.global_step]

    def update_skill(
        self,
        skill: str,
        correct: bool,
        difficulty: float,
        question_ref: dict[str, Any] | None = None,
    ) -> SkillState:
        state = self.get_skill_state(skill)
        difficulty = clamp(difficulty)
        previous_score = state.score

        expected = self.predict_success(skill, difficulty)
        outcome = 1.0 if correct else 0.0

        # Gain Elo stabilise: plus faible lorsque la confiance est grande,
        # plus fort lorsque la question est informative, et ralenti par la fatigue.
        informativeness = 1.0 - min(1.0, abs(state.score - difficulty) / 0.5)
        fatigue_factor = 1.0 - self.get_fatigue()
        k_base = 0.16
        confidence_damping = 1.0 - 0.55 * state.confidence
        k = k_base * (0.65 + 0.35 * informativeness) * confidence_damping * fatigue_factor

        # Reussir une question difficile doit davantage aider ; rater une question facile doit davantage penaliser.
        if correct:
            result_weight = 0.85 + 0.35 * difficulty
        else:
            result_weight = 0.85 + 0.35 * (1.0 - difficulty)

        delta = k * (outcome - expected) * result_weight
        new_score = clamp(state.score + delta)

        surprise = abs(outcome - expected)
        confidence_gain = (0.06 + 0.14 * informativeness) * (1.0 - 0.55 * surprise)
        new_confidence = clamp(state.confidence + (1.0 - state.confidence) * confidence_gain)

        state.score = new_score
        state.confidence = new_confidence
        state.attempts += 1
        state.correct += int(correct)
        state.last_difficulty = difficulty
        state.last_seen_step = self.global_step

        if correct:
            state.streak = max(0, state.streak) + 1
        else:
            state.streak = min(0, state.streak) - 1

        qid = question_id(question_ref) if question_ref else f"{skill}:{difficulty:.3f}:{self.global_step}"
        self._update_review_queue(qid=qid, skill=skill, difficulty=difficulty, correct=correct)

        record = ResponseRecord(
            step=self.global_step,
            question_id=qid,
            skill=skill,
            difficulty=difficulty,
            correct=correct,
            predicted_success=expected,
            score_before=previous_score,
            score_after=new_score,
        )
        self.history.append(record)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

        self.global_step += 1
        self.session_answers += 1

        if self.auto_save:
            self.save()
        return state

    def record_response(self, question: dict[str, Any], correct: bool) -> SkillState:
        skill = normalize_skill_name(question)
        difficulty = normalize_difficulty(question)
        return self.update_skill(skill=skill, correct=correct, difficulty=difficulty, question_ref=question)

    def _update_review_queue(self, qid: str, skill: str, difficulty: float, correct: bool) -> None:
        if correct:
            self.review_queue.pop(qid, None)
            return

        existing = self.review_queue.get(qid)
        if existing is None:
            due_step = self.global_step + 2
            self.review_queue[qid] = ReviewItem(
                question_id=qid,
                skill=skill,
                difficulty=difficulty,
                due_step=due_step,
                priority=1.15,
                errors=1,
            )
            return

        existing.errors += 1
        existing.priority = min(2.5, existing.priority + 0.25)
        existing.due_step = self.global_step + min(5, 1 + existing.errors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": PROFILE_VERSION,
            "student_id": self.student_id,
            "default_score": self.default_score,
            "global_step": self.global_step,
            "session_answers": self.session_answers,
            "skills": {skill: state.to_dict() for skill, state in sorted(self.skills.items())},
            "review_queue": {qid: item.to_dict() for qid, item in sorted(self.review_queue.items())},
            "history": [record.to_dict() for record in self.history[-100:]],
        }

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path is not None else self.profile_path
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: str | Path | None = None) -> None:
        source = Path(path) if path is not None else self.profile_path
        data = json.loads(source.read_text(encoding="utf-8"))

        self.student_id = str(data.get("student_id", self.student_id))
        self.default_score = clamp(float(data.get("default_score", self.default_score)))
        self.global_step = max(0, int(data.get("global_step", 0)))
        self.session_answers = 0
        self.skills = {
            skill: SkillState.from_dict(state_data)
            for skill, state_data in data.get("skills", {}).items()
        }
        self.review_queue = {
            qid: ReviewItem.from_dict(item_data)
            for qid, item_data in data.get("review_queue", {}).items()
        }
        self.history = [ResponseRecord.from_dict(entry) for entry in data.get("history", [])][-self.max_history :]

    def skill_snapshot(self) -> dict[str, dict[str, float]]:
        return {
            skill: {
                "score": round(state.score, 4),
                "confidence": round(state.confidence, 4),
                "attempts": state.attempts,
                "accuracy": round(state.correct / state.attempts, 4) if state.attempts else 0.0,
            }
            for skill, state in sorted(self.skills.items())
        }

    def skill_scores(self) -> dict[str, float]:
        return {skill: round(state.score, 4) for skill, state in sorted(self.skills.items())}


def update_skill(
    skill: str,
    correct: bool,
    difficulty: float,
    student_model: StudentModel,
) -> SkillState:
    """
    API fonctionnelle demandee par le cahier des charges.
    """
    return student_model.update_skill(skill=skill, correct=correct, difficulty=difficulty)


def _recent_question_ids(student_model: StudentModel, window: int = 5) -> set[str]:
    return {record.question_id for record in student_model.history[-window:]}


def _recent_difficulties(student_model: StudentModel, window: int = 6) -> list[float]:
    return [record.difficulty for record in student_model.history[-window:]]


def _skill_weight(student_model: StudentModel, skill: str) -> float:
    state = student_model.get_skill_state(skill)
    weakness = 1.0 - state.score
    uncertainty = 1.0 - state.confidence
    retry_pressure = 0.0

    due_review_count = sum(1 for item in student_model.due_reviews() if item.skill == skill)
    if due_review_count:
        retry_pressure = min(0.35, 0.12 * due_review_count)

    return 0.55 + 1.25 * weakness + 0.45 * uncertainty + retry_pressure


def _difficulty_weight(question_difficulty: float, target_difficulty: float) -> float:
    distance = abs(question_difficulty - target_difficulty)
    if distance > 0.55:
        return 0.04
    sigma = 0.16
    return math.exp(-((distance**2) / (2 * sigma * sigma)))


def _diversity_bonus(question_difficulty: float, recent_difficulties: list[float]) -> float:
    if len(recent_difficulties) < 3:
        return 1.0

    mean_recent = sum(recent_difficulties) / len(recent_difficulties)
    spread = max(recent_difficulties) - min(recent_difficulties)
    if spread >= 0.15:
        return 1.0

    offset = abs(question_difficulty - mean_recent)
    return 1.0 + min(0.18, offset * 0.9)


def select_next_question(questions: list[dict[str, Any]], student_model: StudentModel) -> dict[str, Any]:
    """
    Selection adaptative de la prochaine question.

    Strategie:
    - priorite aux competences faibles ou peu confiantes
    - difficulte cible proche du niveau estime
    - bonus leger pour les revisions dues
    - penalite pour les questions tres recentes
    - tirage aleatoire pondere au lieu d'un choix deterministe
    """
    if not questions:
        raise ValueError("La liste de questions est vide.")

    recent_ids = _recent_question_ids(student_model)
    recent_difficulties = _recent_difficulties(student_model)
    due_reviews = {item.question_id: item for item in student_model.due_reviews()}
    seen_ids = {record.question_id for record in student_model.history}

    weighted_candidates: list[tuple[float, dict[str, Any]]] = []
    for question in questions:
        skill = normalize_skill_name(question)
        difficulty = normalize_difficulty(question)
        qid = question_id(question)
        state = student_model.get_skill_state(skill)

        skill_weight = _skill_weight(student_model, skill)
        target = student_model.target_difficulty(skill)
        difficulty_weight = _difficulty_weight(difficulty, target)
        diversity_bonus = _diversity_bonus(difficulty, recent_difficulties)
        freshness_bonus = 1.06 if qid not in seen_ids else 0.96
        recent_penalty = 0.22 if qid in recent_ids else 1.0

        review_bonus = 1.0
        if qid in due_reviews:
            review_item = due_reviews[qid]
            review_bonus = 1.2 + 0.2 * min(1.0, review_item.priority)

        # Petite exploration pour eviter un systeme trop mecanique.
        exploration_noise = student_model.random.uniform(0.94, 1.06)

        # Si la competence est tres faible, on accepte legerement plus facile que la cible.
        support_bonus = 1.0
        if state.score < 0.35 and difficulty <= state.score + 0.08:
            support_bonus = 1.08

        # Si la competence est forte, on pousse un peu vers des questions plus exigeantes.
        challenge_bonus = 1.0
        if state.score > 0.7 and difficulty >= state.score - 0.02:
            challenge_bonus = 1.06

        weight = (
            skill_weight
            * difficulty_weight
            * diversity_bonus
            * freshness_bonus
            * recent_penalty
            * review_bonus
            * support_bonus
            * challenge_bonus
            * exploration_noise
        )

        if weight > 0:
            weighted_candidates.append((weight, question))

    if not weighted_candidates:
        return student_model.random.choice(questions)

    total_weight = sum(weight for weight, _ in weighted_candidates)
    draw = student_model.random.uniform(0.0, total_weight)
    cursor = 0.0
    for weight, question in weighted_candidates:
        cursor += weight
        if cursor >= draw:
            return question

    return weighted_candidates[-1][1]


def simulate_session(
    questions: list[dict[str, Any]],
    student_model: StudentModel | None = None,
    steps: int = 10,
    seed: int = 42,
    latent_skill_levels: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Simule une session de reponses pour visualiser l'evolution des competences.

    La simulation consomme une liste `questions` deja disponible.
    Elle ne cree aucune nouvelle question.
    """
    if not questions:
        raise ValueError("La simulation a besoin d'au moins une question.")

    rng = random.Random(seed)
    model = student_model or StudentModel(auto_load=False, auto_save=False, random_seed=seed)

    latent: dict[str, float] = {}
    if latent_skill_levels:
        latent.update({skill: clamp(level) for skill, level in latent_skill_levels.items()})

    for question in questions:
        skill = normalize_skill_name(question)
        if skill not in latent:
            baseline = model.get_skill_score(skill)
            latent[skill] = clamp(baseline + rng.uniform(-0.12, 0.12), 0.05, 0.95)

    evolution: list[dict[str, Any]] = []
    for step in range(steps):
        question = select_next_question(questions, model)
        skill = normalize_skill_name(question)
        difficulty = normalize_difficulty(question)
        before = model.get_skill_state(skill).score
        success_probability = logistic((latent[skill] - difficulty) * 7.0)
        correct = rng.random() < success_probability
        model.record_response(question, correct)
        after_state = model.get_skill_state(skill)

        evolution.append(
            {
                "step": step + 1,
                "skill": skill,
                "difficulty": round(difficulty, 3),
                "predicted_success": round(model.history[-1].predicted_success, 3),
                "simulated_success_probability": round(success_probability, 3),
                "correct": correct,
                "score_before": round(before, 3),
                "score_after": round(after_state.score, 3),
                "confidence_after": round(after_state.confidence, 3),
            }
        )

    return evolution


def format_simulation_report(evolution: list[dict[str, Any]], student_model: StudentModel) -> str:
    lines = ["Evolution des competences"]
    for entry in evolution:
        result = "correct" if entry["correct"] else "incorrect"
        lines.append(
            f"Step {entry['step']}: {entry['skill']} | diff={entry['difficulty']:.3f} | "
            f"{entry['score_before']:.3f} -> {entry['score_after']:.3f} | {result}"
        )

    lines.append("")
    lines.append("Etat final par competence")
    for skill, snapshot in student_model.skill_snapshot().items():
        lines.append(
            f"- {skill}: score={snapshot['score']:.3f}, "
            f"confidence={snapshot['confidence']:.3f}, "
            f"attempts={snapshot['attempts']}, accuracy={snapshot['accuracy']:.3f}"
        )
    return "\n".join(lines)


USAGE_EXAMPLE = """
Exemple d'utilisation :

from adaptive_qcm import StudentModel, select_next_question, simulate_session, format_simulation_report

# `questions` est supposee deja disponible dans l'application.
model = StudentModel(profile_path="student_profile.json")

# Boucle reale d'entraînement :
question = select_next_question(questions, model)
# afficher la question a l'eleve...
user_answer = "B"
model.record_response(question, correct=(user_answer == question["answer"]))

# Simulation sur 10 reponses :
demo_model = StudentModel(profile_path="demo_student.json", auto_load=False, auto_save=False, random_seed=7)
evolution = simulate_session(questions, student_model=demo_model, steps=10, seed=7)
print(format_simulation_report(evolution, demo_model))
"""
