import os
import sys
import sqlite3
import importlib.util
from unittest.mock import MagicMock

# Mock streamlit so the UI page can be loaded without errors
mock_st = MagicMock()
mock_st.sidebar.selectbox.return_value = ("fake_session_id", "2026-05-15 10:00:00")
mock_st.tabs.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]

def _mock_columns(arg, **kwargs):
    """Return a list of MagicMocks sized to match the argument."""
    n = arg if isinstance(arg, int) else len(arg)
    return [MagicMock() for _ in range(n)]

mock_st.columns.side_effect = _mock_columns
original_streamlit = sys.modules.get('streamlit')
sys.modules['streamlit'] = mock_st

# Dynamically load the dashboard page since its name starts with a number
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
page_path = os.path.join(project_root, "src", "ui", "pages", "1_Audit_Dashboard.py")
spec = importlib.util.spec_from_file_location("AuditDashboard", page_path)
audit_dashboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_dashboard)

if original_streamlit is not None:
    sys.modules['streamlit'] = original_streamlit
else:
    del sys.modules['streamlit']

def test_get_sessions_ordering_and_format(tmp_path):
    """
    Test that get_sessions returns a list of tuples (session_id, max_timestamp)
    ordered by max_timestamp descending.
    """
    db_path = tmp_path / "test_tutor.db"
    
    # Override the DB_PATH in the loaded module to use our isolated test DB
    audit_dashboard.DB_PATH = str(db_path)
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            student_id TEXT,
            role TEXT,
            content TEXT,
            metadata TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            agent_version TEXT,
            sim_type TEXT,
            total_cost REAL
        )
    ''')
    
    # Insert mock data with specific timestamps
    c.execute("INSERT INTO chat_history (session_id, timestamp) VALUES ('session_A', '2026-05-10 10:00:00')")
    c.execute("INSERT INTO chat_history (session_id, timestamp) VALUES ('session_B', '2026-05-15 10:00:00')")
    c.execute("INSERT INTO chat_history (session_id, timestamp) VALUES ('session_A', '2026-05-12 10:00:00')")
    c.execute("INSERT INTO chat_history (session_id, timestamp) VALUES ('session_C', '2026-05-14 10:00:00')")
    conn.commit()
    conn.close()

    sessions = audit_dashboard.get_sessions()
    
    # Expected ordering: session_B (05-15), session_C (05-14), session_A (05-12 max)
    assert len(sessions) == 3
    
    # Check that they are tuples of (session_id, timestamp)
    assert sessions[0][0] == 'session_B'
    assert sessions[0][1] == '2026-05-15 10:00:00'
    
    assert sessions[1][0] == 'session_C'
    assert sessions[1][1] == '2026-05-14 10:00:00'
    
    assert sessions[2][0] == 'session_A'
    assert sessions[2][1] == '2026-05-12 10:00:00'
