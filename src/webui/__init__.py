"""Web UI modules for Geminer"""

try:
    from .gradio_ui import create_gradio_interface, launch_gradio
except ImportError:
    create_gradio_interface = None
    launch_gradio = None

try:
    from .streamlit_ui import run_streamlit_app
except ImportError:
    run_streamlit_app = None

__all__ = [
    'create_gradio_interface',
    'launch_gradio',
    'run_streamlit_app'
]

