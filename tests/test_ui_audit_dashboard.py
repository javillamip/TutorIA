"""
Tests for the Audit Dashboard UI page (src/ui/pages/1_Audit_Dashboard.py).

Strategy: Because the module filename starts with a digit ('1_Audit_Dashboard'),
Python's importlib cannot resolve it via dotted-path strings. Instead we use
importlib.util.spec_from_file_location to load the module manually and then
patch.object() against the loaded module's function references. AppTest
receives the file path directly, so it also works.
"""

import importlib
import importlib.util
import os
import sqlite3
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

# ---------------------------------------------------------------------------
# Load the dashboard module so we can patch.object its functions
# ---------------------------------------------------------------------------

_DASHBOARD_PATH = os.path.join(os.path.dirname(__file__), "..", "src", "ui", "pages", "1_Audit_Dashboard.py")
_DASHBOARD_PATH = os.path.abspath(_DASHBOARD_PATH)


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("_audit_dashboard", _DASHBOARD_PATH)
    mod = importlib.util.module_from_spec(spec)
    # Don't execute — we only need the module object to resolve patch targets
    return mod, spec


# ---------------------------------------------------------------------------
# Helpers: sqlite3.Row-like mocks
# ---------------------------------------------------------------------------


def _sqlite_row(keys: list, values: list):
    """Create a real sqlite3.Row using an in-memory DB so it quacks correctly."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    col_defs = ", ".join(f"{k} TEXT" for k in keys)
    placeholders = ", ".join("?" * len(values))
    conn.execute(f"CREATE TABLE t ({col_defs})")
    conn.execute(f"INSERT INTO t VALUES ({placeholders})", values)
    return conn.execute("SELECT * FROM t").fetchone()


MOCK_SESSION = ("sim_test_session_abc123", "2026-05-16T01:00:00")

MOCK_SESSION_INFO = _sqlite_row(
    ["student_id", "tau_id", "agent_version", "sim_type"],
    ["sim_Fact-Collector", "05-027", "v2.5.2", "Fact-Collector"],
)

MOCK_CHAT_ROW = _sqlite_row(
    [
        "id",
        "session_id",
        "student_id",
        "role",
        "content",
        "metadata",
        "timestamp",
        "agent_version",
        "sim_type",
        "total_cost",
    ],
    [
        "1",
        "sim_test_session_abc123",
        "sim_Fact-Collector",
        "tutor",
        "¡Hola! Bienvenido a la sesión.",
        '{"mdp_action": "GREETING"}',
        "2026-05-16T01:00:01",
        "v2.5.2",
        "Fact-Collector",
        "0.005",
    ],
)

MOCK_NODE_REPORT = _sqlite_row(
    ["node_id", "report_content", "timestamp", "total_cost"],
    ["n1", "## Reporte del Nodo n1\nEl estudiante dominó el concepto.", "2026-05-16T01:05:00", "0.002"],
)


# ---------------------------------------------------------------------------
# Context manager: patch functions inside the AppTest script namespace
# We intercept at the sqlite3.connect level so the dashboard's local helper
# functions (get_sessions, get_chat_history, etc.) return our mock data.
# ---------------------------------------------------------------------------


def _mock_connect_factory(sessions, session_info, chat_rows, node_reports):
    """Return a sqlite3.connect replacement that feeds deterministic data."""

    def _connect(path):
        conn_mock = MagicMock()
        cursor_mock = MagicMock()
        conn_mock.cursor.return_value = cursor_mock
        conn_mock.__enter__ = lambda s: s
        conn_mock.__exit__ = MagicMock(return_value=False)

        # fetchall returns vary by SQL query content
        def _fetchall():
            sql = cursor_mock.execute.call_args[0][0].strip().lower()
            if "group by session_id" in sql:
                return sessions
            if "node_reports" in sql:
                return node_reports
            if "chat_history" in sql and "limit 1" not in sql:
                return chat_rows
            return []

        def _fetchone():
            return session_info

        cursor_mock.fetchall.side_effect = _fetchall
        cursor_mock.fetchone.side_effect = _fetchone
        conn_mock.row_factory = None
        return conn_mock

    return _connect


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAuditDashboardRendering:
    def test_dashboard_warns_when_no_sessions(self):
        """When DB has no sessions, a warning must be shown."""
        with patch("sqlite3.connect", side_effect=_mock_connect_factory([], None, [], [])):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        warning_text = " ".join(w.value for w in at.warning)
        assert "No hay sesiones" in warning_text, "Expected empty-state warning when DB has no sessions"

    def test_dashboard_shows_session_selector_when_sessions_exist(self):
        """When sessions exist, the sidebar selectbox must be rendered."""
        with patch(
            "sqlite3.connect",
            side_effect=_mock_connect_factory([MOCK_SESSION], MOCK_SESSION_INFO, [MOCK_CHAT_ROW], []),
        ):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        assert len(at.sidebar.selectbox) == 1, "Expected exactly one selectbox in sidebar"

    def test_dashboard_renders_session_metadata(self):
        """Student ID, TAU ID, and tutor version must appear in rendered markdown."""
        with patch(
            "sqlite3.connect",
            side_effect=_mock_connect_factory([MOCK_SESSION], MOCK_SESSION_INFO, [MOCK_CHAT_ROW], []),
        ):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        markdown_text = " ".join(m.value for m in at.markdown)
        assert "05-027" in markdown_text, "TAU ID missing"
        assert "v2.5.2" in markdown_text, "Agent version missing"
        assert "Fact-Collector" in markdown_text, "Sim type missing"

    def test_dashboard_renders_cost_summary(self):
        """Total session cost must be computed and shown."""
        with patch(
            "sqlite3.connect",
            side_effect=_mock_connect_factory([MOCK_SESSION], MOCK_SESSION_INFO, [MOCK_CHAT_ROW], []),
        ):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        markdown_text = " ".join(m.value for m in at.markdown)
        assert "Costo Total" in markdown_text
        assert "0.005" in markdown_text, "Expected cost value in markdown"

    def test_dashboard_renders_chat_messages(self):
        """Tutor message content must appear in chat_message elements."""
        with patch(
            "sqlite3.connect",
            side_effect=_mock_connect_factory([MOCK_SESSION], MOCK_SESSION_INFO, [MOCK_CHAT_ROW], []),
        ):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        all_chat_md = " ".join(md.value for msg in at.chat_message for md in msg.markdown)
        assert "¡Hola! Bienvenido a la sesión." in all_chat_md

    def test_dashboard_renders_node_reports_tab(self):
        """When node reports exist, expanders must be rendered on the reports tab."""
        with patch(
            "sqlite3.connect",
            side_effect=_mock_connect_factory(
                [MOCK_SESSION], MOCK_SESSION_INFO, [MOCK_CHAT_ROW], [MOCK_NODE_REPORT]
            ),
        ):
            at = AppTest.from_file("src/ui/pages/1_Audit_Dashboard.py").run()

        assert not at.exception
        # The node report tab activates expanders for each report
        assert len(at.expander) >= 1, "Expected at least one expander for node reports"
