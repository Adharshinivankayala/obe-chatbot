import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from obe_engine import (
    generate_course_outcomes,
    COMapper,
    calculate_co_attainment,
    calculate_po_pso_attainment,
    build_question_max_marks
)

st.set_page_config(page_title="OBE AI Chatbot", layout="wide")
st.title("🎓 AI-based OBE Chatbot System")
st.markdown("Automates CO generation, question-CO mapping, and attainment calculation.")

# --------------------------
# Session state initialization
# --------------------------
if "cos" not in st.session_state:
    st.session_state.cos = []
if "q_map" not in st.session_state:
    st.session_state.q_map = []
if "co_df" not in st.session_state:
    st.session_state.co_df = pd.DataFrame()
if "po_df" not in st.session_state:
    st.session_state.po_df = pd.DataFrame()
if "pso_df" not in st.session_state:
    st.session_state.pso_df = pd.DataFrame()

# --------------------------
# Sidebar
# --------------------------
st.sidebar.header("Project Steps")
st.sidebar.write("1. Enter syllabus, POs, PSOs")
st.sidebar.write("2. Generate COs")
st.sidebar.write("3. Enter exam questions")
st.sidebar.write("4. Upload marks CSV")
st.sidebar.write("5. Calculate attainment")

# --------------------------
# Input section
# --------------------------
st.header("1. Enter Course Inputs")

col1, col2 = st.columns(2)

with col1:
    syllabus = st.text_area(
        "Paste Course Syllabus",
        height=180,
        placeholder="Example:\nUnit 1: Introduction to Machine Learning\nUnit 2: Regression\nUnit 3: Classification\n..."
    )

with col2:
    po_input = st.text_area(
        "Program Outcomes (one per line)",
        height=120,
        placeholder="PO1\nPO2\nPO3\nPO4"
    )
    pso_input = st.text_area(
        "Program Specific Outcomes (one per line)",
        height=100,
        placeholder="PSO1\nPSO2"
    )

if st.button("Generate Course Outcomes"):
    pos = [x.strip() for x in po_input.split("\n") if x.strip()]
    psos = [x.strip() for x in pso_input.split("\n") if x.strip()]

    st.session_state.cos = generate_course_outcomes(syllabus, pos, psos)
    st.success("Course Outcomes generated successfully.")

# --------------------------
# Show COs
# --------------------------
if st.session_state.cos:
    st.header("2. Generated Course Outcomes")

    co_rows = []
    for co in st.session_state.cos:
        co_rows.append({
            "CO ID": co["co_id"],
            "CO Text": co["co_text"],
            "BT Level": co["bt_level"],
            "Mapped POs": ", ".join(co["mapped_pos"]),
            "Mapped PSOs": ", ".join(co["mapped_psos"])
        })
    st.dataframe(pd.DataFrame(co_rows), use_container_width=True)

# --------------------------
# Question paper section
# --------------------------
st.header("3. Examination Configuration")

exam_type = st.selectbox(
    "Type of Exam",
    ["Formative Assessment", "Summative Assessment"]
)

num_questions = st.number_input("Number of Questions", min_value=1, max_value=20, value=3, step=1)

questions = []
question_marks = []

for i in range(int(num_questions)):
    q_col1, q_col2 = st.columns([4, 1])
    with q_col1:
        q_text = st.text_input(f"Question Q{i+1}", key=f"q_{i}")
    with q_col2:
        q_mark = st.number_input(f"Marks Q{i+1}", min_value=1, max_value=100, value=10, step=1, key=f"m_{i}")
    questions.append(q_text)
    question_marks.append((f"Q{i+1}", q_mark))

if st.button("Map Questions to COs"):
    valid_questions = [q for q in questions if q.strip()]
    if not st.session_state.cos:
        st.error("Generate Course Outcomes first.")
    elif len(valid_questions) == 0:
        st.error("Enter at least one question.")
    else:
        mapper = COMapper()
        st.session_state.q_map = mapper.map_questions_to_cos(questions, st.session_state.cos)
        st.success("Questions mapped to COs successfully.")

# --------------------------
# Show question mapping
# --------------------------
if st.session_state.q_map:
    st.header("4. Question → CO Mapping")
    st.dataframe(pd.DataFrame(st.session_state.q_map), use_container_width=True)

# --------------------------
# Marks upload
# --------------------------
st.header("5. Upload Student Marks")

uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

marks_df = None
if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        marks_df = pd.read_csv(uploaded_file)
    else:
        marks_df = pd.read_excel(uploaded_file)

    st.subheader("Uploaded Marks Data")
    st.dataframe(marks_df, use_container_width=True)

# --------------------------
# Calculation section
# --------------------------
threshold = st.slider("Attainment Threshold %", min_value=40, max_value=100, value=60)

if st.button("Calculate CO / PO / PSO Attainment"):
    if marks_df is None:
        st.error("Please upload student marks file.")
    elif not st.session_state.q_map:
        st.error("Please map questions to COs first.")
    else:
        q_max_marks = build_question_max_marks(question_marks)

        st.session_state.co_df = calculate_co_attainment(
            marks_df=marks_df,
            q_co_map=st.session_state.q_map,
            question_max_marks=q_max_marks,
            threshold_percent=threshold
        )

        st.session_state.po_df, st.session_state.pso_df = calculate_po_pso_attainment(
            st.session_state.co_df,
            st.session_state.cos
        )

        st.success("Attainment calculated successfully.")

# --------------------------
# Results
# --------------------------
if not st.session_state.co_df.empty:
    st.header("6. CO Attainment")
    st.dataframe(st.session_state.co_df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.bar(st.session_state.co_df["CO"], st.session_state.co_df["Attainment %"])
    ax.set_title("CO Attainment")
    ax.set_ylabel("Attainment %")
    st.pyplot(fig)

if not st.session_state.po_df.empty:
    st.header("7. PO Attainment")
    st.dataframe(st.session_state.po_df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.bar(st.session_state.po_df["PO"], st.session_state.po_df["Attainment %"])
    ax.set_title("PO Attainment")
    ax.set_ylabel("Attainment %")
    st.pyplot(fig)

if not st.session_state.pso_df.empty:
    st.header("8. PSO Attainment")
    st.dataframe(st.session_state.pso_df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.bar(st.session_state.pso_df["PSO"], st.session_state.pso_df["Attainment %"])
    ax.set_title("PSO Attainment")
    ax.set_ylabel("Attainment %")
    st.pyplot(fig)