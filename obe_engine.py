import re
import math
import pandas as pd
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Bloom's Taxonomy keyword map
# -----------------------------
BT_KEYWORDS = {
    "Remember": [
        "define", "list", "name", "recall", "identify", "state", "mention"
    ],
    "Understand": [
        "explain", "describe", "summarize", "discuss", "classify", "illustrate"
    ],
    "Apply": [
        "solve", "use", "implement", "apply", "demonstrate", "execute", "calculate"
    ],
    "Analyze": [
        "analyze", "differentiate", "compare", "contrast", "examine", "test", "inspect"
    ],
    "Evaluate": [
        "evaluate", "justify", "critique", "validate", "argue", "assess"
    ],
    "Create": [
        "design", "develop", "construct", "propose", "formulate", "create"
    ]
}


def detect_bt_level(question: str) -> str:
    q = question.lower()
    for level, words in BT_KEYWORDS.items():
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", q):
                return level
    return "Understand"


def extract_syllabus_topics(syllabus: str, max_topics: int = 6):
    lines = [line.strip("•- \t") for line in syllabus.split("\n") if line.strip()]
    clean_lines = [line for line in lines if len(line.split()) >= 2]

    if not clean_lines:
        text = syllabus.replace("\n", " ")
        chunks = [c.strip() for c in text.split(",") if c.strip()]
        clean_lines = chunks

    topics = clean_lines[:max_topics]
    return topics


def bt_verb_for_topic(index: int) -> str:
    verbs = ["Understand", "Apply", "Analyze", "Evaluate", "Create", "Understand"]
    return verbs[index % len(verbs)]


def generate_course_outcomes(syllabus: str, pos: list[str], psos: list[str]):
    topics = extract_syllabus_topics(syllabus, max_topics=5)

    if not topics:
        topics = [
            "core concepts of the course",
            "problem solving techniques",
            "analytical methods",
            "practical applications"
        ]

    cos = []
    for i, topic in enumerate(topics, start=1):
        bt_level = bt_verb_for_topic(i - 1)
        if bt_level == "Understand":
            text = f"CO{i}: Explain and understand {topic}."
        elif bt_level == "Apply":
            text = f"CO{i}: Apply concepts of {topic} to solve domain problems."
        elif bt_level == "Analyze":
            text = f"CO{i}: Analyze {topic} using suitable methods and techniques."
        elif bt_level == "Evaluate":
            text = f"CO{i}: Evaluate approaches related to {topic} for effectiveness and suitability."
        else:
            text = f"CO{i}: Design or develop solutions based on {topic}."

        mapped_pos = pos[: min(2, len(pos))] if i == 1 else pos[max(0, i - 2): min(len(pos), i)]
        mapped_psos = psos[:1] if i % 2 == 0 and psos else []

        cos.append({
            "co_id": f"CO{i}",
            "co_text": text,
            "bt_level": bt_level,
            "mapped_pos": mapped_pos,
            "mapped_psos": mapped_psos
        })

    return cos


class COMapper:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def map_questions_to_cos(self, questions: list[str], cos: list[dict]):
        co_texts = [co["co_text"] for co in cos]
        co_ids = [co["co_id"] for co in cos]

        co_embeddings = self.model.encode(co_texts)
        q_embeddings = self.model.encode(questions)

        sim = cosine_similarity(q_embeddings, co_embeddings)

        results = []
        for i, question in enumerate(questions):
            best_idx = int(np.argmax(sim[i]))
            results.append({
                "question_no": f"Q{i+1}",
                "question_text": question,
                "mapped_co": co_ids[best_idx],
                "bt_level": detect_bt_level(question),
                "similarity_score": round(float(sim[i][best_idx]), 4)
            })
        return results


def calculate_co_attainment(
    marks_df: pd.DataFrame,
    q_co_map: list[dict],
    question_max_marks: dict,
    threshold_percent: float = 60.0
):
    co_student_scores = defaultdict(list)
    co_student_max = defaultdict(list)

    for _, row in marks_df.iterrows():
        for item in q_co_map:
            q = item["question_no"]
            co = item["mapped_co"]

            if q in marks_df.columns and q in question_max_marks:
                co_student_scores[co].append(row[q])
                co_student_max[co].append(question_max_marks[q])

    attainment_rows = []
    for co in sorted(co_student_scores.keys()):
        scores = np.array(co_student_scores[co], dtype=float)
        max_scores = np.array(co_student_max[co], dtype=float)

        percentages = (scores / max_scores) * 100
        attained = np.sum(percentages >= threshold_percent)
        total = len(percentages)

        attainment_percent = round((attained / total) * 100, 2) if total > 0 else 0.0

        if attainment_percent >= 70:
            level = "Level 3"
        elif attainment_percent >= 60:
            level = "Level 2"
        else:
            level = "Level 1"

        attainment_rows.append({
            "CO": co,
            "Attainment %": attainment_percent,
            "Level": level
        })

    return pd.DataFrame(attainment_rows)


def calculate_po_pso_attainment(co_df: pd.DataFrame, cos: list[dict]):
    co_att_map = {
        row["CO"]: row["Attainment %"]
        for _, row in co_df.iterrows()
    }

    po_values = defaultdict(list)
    pso_values = defaultdict(list)

    for co in cos:
        co_id = co["co_id"]
        att = co_att_map.get(co_id, 0)

        for po in co["mapped_pos"]:
            po_values[po].append(att)

        for pso in co["mapped_psos"]:
            pso_values[pso].append(att)

    po_rows = []
    for po, vals in po_values.items():
        po_rows.append({
            "PO": po,
            "Attainment %": round(sum(vals) / len(vals), 2)
        })

    pso_rows = []
    for pso, vals in pso_values.items():
        pso_rows.append({
            "PSO": pso,
            "Attainment %": round(sum(vals) / len(vals), 2)
        })

    return pd.DataFrame(po_rows), pd.DataFrame(pso_rows)


def build_question_max_marks(question_marks_input: list[tuple[str, int]]):
    return {q: int(m) for q, m in question_marks_input}