import pytest
from streamlit.testing.v1 import AppTest

def test_ui_app_landing_page():
    """Test that the main landing page loads without exceptions and shows expected titles."""
    at = AppTest.from_file("src/ui/app.py").run()
    
    # Assert no exceptions during rendering
    assert not at.exception
    
    # Assert main title exists
    assert at.title[0].value == "🎓 Sistema de Tutoría Inteligente (TutorIA)"
    
    # Assert markdown sections are present
    markdown_content = " ".join([m.value for m in at.markdown])
    assert "Bienvenido al **Panel de Control de TutorIA**" in markdown_content
    assert "Chat en Vivo" in markdown_content
