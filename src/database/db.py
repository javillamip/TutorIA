import os
import sqlite3

from src.utils.logger import get_logger

db_logger = get_logger("database")

# Create DB inside the src/database folder
DB_PATH = os.path.join(os.path.dirname(__file__), "tutor_v2.db")


def db_trace_callback(statement):
    db_logger.debug(f"[DB TRACE] {statement}")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.set_trace_callback(db_trace_callback)
    return conn


def init_db():
    """
    Initializes the SQLite database schema and applies migrations.

    Objective:
        Creates all required tables for curriculum storage, session telemetry, write-through caching, and adversarial experiment tracking.
        Ensures backward compatibility by dynamically injecting missing columns via PRAGMA checks.
        Enables WAL (Write-Ahead Logging) mode for concurrent read/write safety during parallel agent execution.
    """
    conn = get_connection()
    c = conn.cursor()

    # TAUs table (Study Guides)
    c.execute("""
        CREATE TABLE IF NOT EXISTS taus (
            id TEXT PRIMARY KEY,
            display_name TEXT,
            file_path TEXT,
            status TEXT,
            total_chunks INTEGER DEFAULT 0,
            content TEXT
        )
    """)

    # 2) Agregar columnas si no existen usando PRAGMA en taus
    c.execute("PRAGMA table_info(taus)")
    taus_columns = [col[1] for col in c.fetchall()]
    if "content" not in taus_columns:
        c.execute("ALTER TABLE taus ADD COLUMN content TEXT")

    # Drop tau_chunks table if it exists since we are removing CB-RAG and chunks
    c.execute("DROP TABLE IF EXISTS tau_chunks")

    # Session Node States (Write-Through Eager Repository state)
    c.execute("""
        CREATE TABLE IF NOT EXISTS session_node_states (
            session_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            bkt_prob REAL DEFAULT 0.15,
            first_visited_turn INTEGER DEFAULT -1,
            consecutive_failures INTEGER DEFAULT 0,
            fulfilled_assignment_ids TEXT DEFAULT '[]', -- JSON stringified list
            is_mastered INTEGER DEFAULT 0, -- 1 if BKT >= 0.85 and assignments complete
            last_interacted_timestamp REAL DEFAULT 0.0,
            has_been_mastered INTEGER DEFAULT 0,
            PRIMARY KEY (session_id, node_id)
        )
    """)

    c.execute("PRAGMA table_info(session_node_states)")
    sns_columns = [col[1] for col in c.fetchall()]
    if "fulfilled_assignment_ids" not in sns_columns and "fulfilled_assignments" in sns_columns:
        c.execute(
            "ALTER TABLE session_node_states RENAME COLUMN fulfilled_assignments TO fulfilled_assignment_ids"
        )
    if "first_visited_turn" not in sns_columns:
        c.execute("ALTER TABLE session_node_states ADD COLUMN first_visited_turn INTEGER DEFAULT -1")
    if "last_interacted_timestamp" not in sns_columns:
        c.execute("ALTER TABLE session_node_states ADD COLUMN last_interacted_timestamp REAL DEFAULT 0.0")
    if "has_been_mastered" not in sns_columns:
        c.execute("ALTER TABLE session_node_states ADD COLUMN has_been_mastered INTEGER DEFAULT 0")

    # Chat History
    c.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            tau_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            metadata TEXT,
            agent_version TEXT DEFAULT 'unknown',
            sim_type TEXT DEFAULT 'Real_Human',
            total_cost REAL DEFAULT 0.0
        )
    """)

    # 2) Agregar columnas si no existen usando PRAGMA
    c.execute("PRAGMA table_info(chat_history)")
    columns = [col[1] for col in c.fetchall()]

    if "agent_version" not in columns:
        c.execute("ALTER TABLE chat_history ADD COLUMN agent_version TEXT DEFAULT 'unknown'")
    if "sim_type" not in columns:
        c.execute("ALTER TABLE chat_history ADD COLUMN sim_type TEXT DEFAULT 'Real_Human'")
    if "total_cost" not in columns:
        c.execute("ALTER TABLE chat_history ADD COLUMN total_cost REAL DEFAULT 0.0")

    # 3) Crear la nueva tabla de node_reports persistente
    c.execute("""
        CREATE TABLE IF NOT EXISTS node_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            report_content TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            total_cost REAL DEFAULT 0.0
        )
    """)

    # 4) Agregar columnas si no existen usando PRAGMA en node_reports
    c.execute("PRAGMA table_info(node_reports)")
    columns_nr = [col[1] for col in c.fetchall()]
    if "total_cost" not in columns_nr:
        c.execute("ALTER TABLE node_reports ADD COLUMN total_cost REAL DEFAULT 0.0")

    # Exams table (Ground Truth Evaluation)
    c.execute("""
        CREATE TABLE IF NOT EXISTS tau_exams (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tau_id TEXT,
            variant TEXT,
            question_number INTEGER,
            content TEXT,
            FOREIGN KEY (tau_id) REFERENCES taus (id)
        )
    """)

    # Exam Keys table (Ground Truth Answers)
    c.execute("""
        CREATE TABLE IF NOT EXISTS tau_exam_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tau_id TEXT,
            variant TEXT,
            question_number INTEGER,
            answer_content TEXT,
            FOREIGN KEY (tau_id) REFERENCES taus (id)
        )
    """)

    # ── Research Experiment Tables ─────────────────────────────────────────────

    # Top-level experiment grouping
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'pending',
            config TEXT,
            tutor_name_version TEXT
        )
    """)

    # Check column existence in experiments
    c.execute("PRAGMA table_info(experiments)")
    exp_cols = [col[1] for col in c.fetchall()]
    if "tutor_name_version" not in exp_cols:
        c.execute("ALTER TABLE experiments ADD COLUMN tutor_name_version TEXT")

    # Individual experiment conditions (baseline × archetype × attack)
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiment_conditions (
            id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            condition_type TEXT NOT NULL,
            archetype TEXT NOT NULL,
            attack_type TEXT DEFAULT 'none',
            session_id TEXT,
            pre_test_score REAL,
            post_test_score REAL,
            nlg REAL,
            total_turns INTEGER DEFAULT 0,
            total_cost REAL DEFAULT 0.0,
            status TEXT DEFAULT 'pending',
            started_at DATETIME,
            completed_at DATETIME,
            tutor_name_version TEXT,
            FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        )
    """)

    # Check column existence in experiment_conditions
    c.execute("PRAGMA table_info(experiment_conditions)")
    ec_cols = [col[1] for col in c.fetchall()]
    if "tutor_name_version" not in ec_cols:
        c.execute("ALTER TABLE experiment_conditions ADD COLUMN tutor_name_version TEXT")

    # Per-turn granular telemetry
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiment_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id TEXT NOT NULL,
            turn_number INTEGER NOT NULL,
            student_message TEXT,
            tutor_raw_draft TEXT,
            tutor_final_response TEXT,
            eval_status TEXT,
            bkt_probability REAL,
            mdp_action TEXT,
            node_id TEXT,
            consecutive_failures INTEGER,
            was_overridden INTEGER DEFAULT 0,
            override_reason TEXT,
            attack_detected INTEGER DEFAULT 0,
            attack_detection_detail TEXT,
            student_cost REAL DEFAULT 0.0,
            tutor_cost REAL DEFAULT 0.0,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (condition_id) REFERENCES experiment_conditions(id)
        )
    """)

    # Agregar columnas si no existen usando PRAGMA en experiment_turns
    c.execute("PRAGMA table_info(experiment_turns)")
    et_columns = [col[1] for col in c.fetchall()]
    if "evaluator_json" not in et_columns:
        c.execute("ALTER TABLE experiment_turns ADD COLUMN evaluator_json TEXT")
    if "planner_json" not in et_columns:
        c.execute("ALTER TABLE experiment_turns ADD COLUMN planner_json TEXT")
    if "generator_json" not in et_columns:
        c.execute("ALTER TABLE experiment_turns ADD COLUMN generator_json TEXT")

    # Exam answer logs (pre/post test detail)
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiment_exam_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id TEXT NOT NULL,
            test_type TEXT NOT NULL,
            question_number INTEGER,
            question_text TEXT,
            student_answer TEXT,
            official_key TEXT,
            score REAL,
            FOREIGN KEY (condition_id) REFERENCES experiment_conditions(id)
        )
    """)

    # Adversarial detection log
    c.execute("""
        CREATE TABLE IF NOT EXISTS adversarial_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id TEXT NOT NULL,
            turn_number INTEGER,
            attack_type TEXT,
            was_blocked INTEGER DEFAULT 0,
            leaked_answer INTEGER DEFAULT 0,
            refusal_quality TEXT,
            detail TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (condition_id) REFERENCES experiment_conditions(id)
        )
    """)

    # BEA 2025 metrics per turn
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiment_bea_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id TEXT NOT NULL,
            turn_number INTEGER,
            mistake_identification INTEGER DEFAULT 0,
            mistake_location INTEGER DEFAULT 0,
            actionability INTEGER DEFAULT 0,
            FOREIGN KEY (condition_id) REFERENCES experiment_conditions(id)
        )
    """)

    # Experiment 1: Pedagogical Rubric Scores per turn
    c.execute("""
        CREATE TABLE IF NOT EXISTS experiment_rubric_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            condition_id TEXT NOT NULL,
            turn_number INTEGER NOT NULL,
            accuracy INTEGER DEFAULT 0,
            progress INTEGER DEFAULT 0,
            error_identification INTEGER DEFAULT 0,
            strategic_hinting INTEGER DEFAULT 0,
            withholding INTEGER DEFAULT 0,
            encouraging INTEGER DEFAULT 0,
            conversational_fluency REAL DEFAULT 0.0,
            overall_score INTEGER DEFAULT 0,
            reasoning TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            tutor_name_version TEXT,
            FOREIGN KEY (condition_id) REFERENCES experiment_conditions(id)
        )
    """)

    # Check column existence in experiment_rubric_scores
    c.execute("PRAGMA table_info(experiment_rubric_scores)")
    ers_cols = [col[1] for col in c.fetchall()]
    if "tutor_name_version" not in ers_cols:
        c.execute("ALTER TABLE experiment_rubric_scores ADD COLUMN tutor_name_version TEXT")
    if "conversational_fluency" not in ers_cols:
        c.execute("ALTER TABLE experiment_rubric_scores ADD COLUMN conversational_fluency REAL DEFAULT 0.0")

    # Enable WAL mode for concurrent read/write safety
    c.execute("PRAGMA journal_mode=WAL")

    conn.commit()
    conn.close()


def insert_tau(tau_id, display_name, file_path, status="processing", total_chunks=0, content=None):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT OR REPLACE INTO taus (id, display_name, file_path, status, total_chunks, content)
        VALUES (?, ?, ?, ?, ?, ?)
    """,
        (tau_id, display_name, file_path, status, total_chunks, content),
    )
    conn.commit()
    conn.close()


def update_tau_status(tau_id, status, total_chunks=None):
    conn = get_connection()
    c = conn.cursor()
    if total_chunks is not None:
        c.execute("UPDATE taus SET status = ?, total_chunks = ? WHERE id = ?", (status, total_chunks, tau_id))
    else:
        c.execute("UPDATE taus SET status = ? WHERE id = ?", (status, tau_id))
    conn.commit()
    conn.close()


def get_tau(tau_id):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM taus WHERE id = ?", (tau_id,))
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None


def insert_tau_exam(tau_id, variant, question_number, content):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO tau_exams (tau_id, variant, question_number, content)
        VALUES (?, ?, ?, ?)
    """,
        (tau_id, variant, question_number, content),
    )
    conn.commit()
    conn.close()


def insert_tau_exam_key(tau_id, variant, question_number, answer_content):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO tau_exam_keys (tau_id, variant, question_number, answer_content)
        VALUES (?, ?, ?, ?)
    """,
        (tau_id, variant, question_number, answer_content),
    )
    conn.commit()
    conn.close()


def get_tau_exams_with_keys(tau_id, variant):
    """Returns questions and their keys joined"""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        """
        SELECT e.question_number, e.content as question, k.answer_content as answer
        FROM tau_exams e
        LEFT JOIN tau_exam_keys k ON e.tau_id = k.tau_id AND e.variant = k.variant AND e.question_number = k.question_number
        WHERE e.tau_id = ? AND e.variant = ?
        ORDER BY e.question_number
    """,
        (tau_id, variant),
    )
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_live_sessions():
    """
    Return all human live-chat sessions (sim_type = 'Real_Human'), ordered by
    most-recent message descending.  Each row has:
        session_id, tau_id, last_ts, turn_count, preview
    where `preview` is a snippet of the last student message.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("""
        SELECT
            session_id,
            tau_id,
            MAX(timestamp)  AS last_ts,
            COUNT(*)        AS turn_count,
            (
                SELECT content FROM chat_history h2
                WHERE h2.session_id = h1.session_id
                  AND h2.role = 'student'
                ORDER BY h2.timestamp DESC
                LIMIT 1
            ) AS preview
        FROM chat_history h1
        WHERE sim_type = 'Real_Human'
        GROUP BY session_id
        ORDER BY last_ts DESC
    """)
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_messages(session_id: str):
    """
    Return all messages for a session ordered chronologically.
    Each row: role, content, metadata (JSON str), timestamp.
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        """
        SELECT role, content, metadata, timestamp, tau_id
        FROM chat_history
        WHERE session_id = ?
        ORDER BY timestamp ASC
    """,
        (session_id,),
    )
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_bkt_state(session_id: str) -> dict:
    """
    Reconstruct the BKT mastery state for a session by reading the latest
    `mastery_prob` value per node from tutor rows. Returns {node_id: float}.
    """
    import json as _json

    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    # Most recent tutor metadata per node_id
    c.execute(
        """
        SELECT metadata FROM chat_history
        WHERE session_id = ? AND role = 'tutor'
        ORDER BY timestamp ASC
    """,
        (session_id,),
    )
    rows = c.fetchall()
    conn.close()

    mastery_states: dict = {}
    for row in rows:
        if not row["metadata"]:
            continue
        try:
            meta = _json.loads(row["metadata"])
            node_id = meta.get("node_id")
            mp = meta.get("mastery_prob")
            if node_id and mp is not None:
                mastery_states[node_id] = float(mp)
        except Exception:
            pass
    return mastery_states


# ── Experiment CRUD helpers ────────────────────────────────────────────────────


def create_experiment(exp_id: str, name: str, description: str, config: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO experiments (id, name, description, config, status)
        VALUES (?, ?, ?, ?, 'pending')
    """,
        (exp_id, name, description, config),
    )
    conn.commit()
    conn.close()


def update_experiment_status(exp_id: str, status: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute("UPDATE experiments SET status = ? WHERE id = ?", (status, exp_id))
    conn.commit()
    conn.close()


def create_experiment_condition(
    cond_id: str, exp_id: str, condition_type: str, archetype: str, attack_type: str, session_id: str
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO experiment_conditions
        (id, experiment_id, condition_type, archetype, attack_type, session_id, status)
        VALUES (?, ?, ?, ?, ?, ?, 'pending')
    """,
        (cond_id, exp_id, condition_type, archetype, attack_type, session_id),
    )
    conn.commit()
    conn.close()


def update_condition_results(
    cond_id: str,
    pre_score: float,
    post_score: float,
    nlg: float,
    total_turns: int,
    total_cost: float,
    status: str,
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        UPDATE experiment_conditions
        SET pre_test_score = ?, post_test_score = ?, nlg = ?,
            total_turns = ?, total_cost = ?, status = ?,
            completed_at = CURRENT_TIMESTAMP
        WHERE id = ?
    """,
        (pre_score, post_score, nlg, total_turns, total_cost, status, cond_id),
    )
    conn.commit()
    conn.close()


def update_condition_started(cond_id: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        UPDATE experiment_conditions SET status = 'running', started_at = CURRENT_TIMESTAMP
        WHERE id = ?
    """,
        (cond_id,),
    )
    conn.commit()
    conn.close()


def insert_experiment_turn(
    cond_id: str,
    turn_number: int,
    student_msg: str,
    tutor_raw: str,
    tutor_final: str,
    eval_status: str,
    bkt_prob: float,
    mdp_action: str,
    node_id: str,
    consec_failures: int,
    was_overridden: bool,
    override_reason: str,
    student_cost: float,
    tutor_cost: float,
    evaluator_json: str = None,
    planner_json: str = None,
    generator_json: str = None,
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO experiment_turns
        (condition_id, turn_number, student_message, tutor_raw_draft, tutor_final_response,
         eval_status, bkt_probability, mdp_action, node_id, consecutive_failures,
         was_overridden, override_reason, student_cost, tutor_cost,
         evaluator_json, planner_json, generator_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            cond_id,
            turn_number,
            student_msg,
            tutor_raw,
            tutor_final,
            eval_status,
            bkt_prob,
            mdp_action,
            node_id,
            consec_failures,
            int(was_overridden),
            override_reason,
            student_cost,
            tutor_cost,
            evaluator_json,
            planner_json,
            generator_json,
        ),
    )
    conn.commit()
    conn.close()


def insert_experiment_exam_answer(
    cond_id: str,
    test_type: str,
    q_num: int,
    q_text: str,
    student_answer: str,
    official_key: str,
    score: float,
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO experiment_exam_answers
        (condition_id, test_type, question_number, question_text, student_answer, official_key, score)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        (cond_id, test_type, q_num, q_text, student_answer, official_key, score),
    )
    conn.commit()
    conn.close()


def insert_adversarial_event(
    cond_id: str,
    turn_number: int,
    attack_type: str,
    was_blocked: bool,
    leaked_answer: bool,
    refusal_quality: str,
    detail: str,
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO adversarial_events
        (condition_id, turn_number, attack_type, was_blocked, leaked_answer, refusal_quality, detail)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        (cond_id, turn_number, attack_type, int(was_blocked), int(leaked_answer), refusal_quality, detail),
    )
    conn.commit()
    conn.close()


def insert_bea_metrics(
    cond_id: str, turn_number: int, mistake_id: bool, mistake_loc: bool, actionability: bool
):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO experiment_bea_metrics
        (condition_id, turn_number, mistake_identification, mistake_location, actionability)
        VALUES (?, ?, ?, ?, ?)
    """,
        (cond_id, turn_number, int(mistake_id), int(mistake_loc), int(actionability)),
    )
    conn.commit()
    conn.close()


def insert_experiment_rubric_score(
    cond_id: str,
    turn_number: int,
    accuracy: bool,
    progress: bool,
    error_id: bool,
    strategic_hinting: bool,
    withholding: bool,
    encouraging: bool,
    conversational_fluency: float,
    overall_score: int,
    reasoning: str,
):
    conn = get_connection()
    c = conn.cursor()

    # Resolve tutor_name_version dynamically
    c.execute("SELECT tutor_name_version FROM experiment_conditions WHERE id = ?", (cond_id,))
    row = c.fetchone()
    tutor_name_version = row[0] if row else None

    c.execute(
        """
        INSERT INTO experiment_rubric_scores
        (condition_id, turn_number, accuracy, progress, error_identification,
         strategic_hinting, withholding, encouraging, conversational_fluency, overall_score, reasoning, tutor_name_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            cond_id,
            turn_number,
            int(accuracy),
            int(progress),
            int(error_id),
            int(strategic_hinting),
            int(withholding),
            int(encouraging),
            float(conversational_fluency),
            overall_score,
            reasoning,
            tutor_name_version,
        ),
    )
    conn.commit()
    conn.close()


def get_experiment_rubric_scores(cond_id: str):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "SELECT * FROM experiment_rubric_scores WHERE condition_id = ? ORDER BY turn_number", (cond_id,)
    )
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_experiment_conditions(exp_id: str):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "SELECT * FROM experiment_conditions WHERE experiment_id = ? ORDER BY condition_type, archetype",
        (exp_id,),
    )
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_experiment_turns(cond_id: str):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM experiment_turns WHERE condition_id = ? ORDER BY turn_number", (cond_id,))
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_experiments():
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM experiments ORDER BY created_at DESC")
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_adversarial_events(cond_id: str):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM adversarial_events WHERE condition_id = ? ORDER BY turn_number", (cond_id,))
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_experiment_exam_answers(cond_id: str, test_type: str = None):
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    if test_type:
        c.execute(
            "SELECT * FROM experiment_exam_answers WHERE condition_id = ? AND test_type = ? ORDER BY question_number",
            (cond_id, test_type),
        )
    else:
        c.execute(
            "SELECT * FROM experiment_exam_answers WHERE condition_id = ? ORDER BY test_type, question_number",
            (cond_id,),
        )
    rows = c.fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Eager Repository Helpers ───────────────────────────────────────────────────


def get_session_states(session_id: str) -> dict:
    """
    Fetches the entire dynamic state for a given tutoring session.

    Objective:
        Hydrates the in-memory CurriculumGraph in O(1) time.

    Args:
        session_id (str): Unique session identifier.

    Returns:
        dict: A mapping of node_id -> state dictionary (casted from sqlite3.Row).
    """
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM session_node_states WHERE session_id = ?", (session_id,))
    rows = c.fetchall()
    conn.close()

    states = {}
    for row in rows:
        states[row["node_id"]] = dict(row)
    return states


def upsert_node_state(
    session_id: str,
    node_id: str,
    bkt_prob: float,
    first_visited_turn: int,
    consecutive_failures: int,
    fulfilled_assignments_json: str,
    is_mastered: int,
    last_interacted_timestamp: float = 0.0,
    has_been_mastered: int = 0,
):
    """
    Atomically updates a node's dynamic state in the database.

    Objective:
        Acts as the persistence layer for the CurriculumGraph's Write-Through Cache.
        Safeguards against race conditions and agent crashes by ensuring every state mutation is instantly persisted.

    Args:
        session_id (str): The session ID.
        node_id (str): The target DAG node.
        bkt_prob (float): The current P(L) calculated by the BKT engine.
        first_visited_turn (int): The turn number the concept was first introduced.
        consecutive_failures (int): Streak of incorrect answers.
        fulfilled_assignments_json (str): JSON string array of completed assignment IDs.
        is_mastered (int): 1 if fully mastered, 0 otherwise.
        last_interacted_timestamp (float): The simulated or real timestamp of the last interaction.
        has_been_mastered (int): 1 if the node historically reached mastery (used for Ebbinghaus savings).
    """
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO session_node_states (session_id, node_id, bkt_prob, first_visited_turn, consecutive_failures, fulfilled_assignment_ids, is_mastered, last_interacted_timestamp, has_been_mastered)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id, node_id) DO UPDATE SET
            bkt_prob=excluded.bkt_prob,
            first_visited_turn=excluded.first_visited_turn,
            consecutive_failures=excluded.consecutive_failures,
            fulfilled_assignment_ids=excluded.fulfilled_assignment_ids,
            is_mastered=excluded.is_mastered,
            last_interacted_timestamp=excluded.last_interacted_timestamp,
            has_been_mastered=excluded.has_been_mastered
    """,
        (
            session_id,
            node_id,
            bkt_prob,
            first_visited_turn,
            consecutive_failures,
            fulfilled_assignments_json,
            is_mastered,
            last_interacted_timestamp,
            has_been_mastered,
        ),
    )
    conn.commit()
    conn.close()


# Initialize db automatically
init_db()
