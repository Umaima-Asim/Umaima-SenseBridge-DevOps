"""
SenseBridge AI
An AI-Powered Multi-Accessibility Assistant

Main application entry point built with Streamlit.

This file provides a welcome page with three accessibility mode cards
and navigates to the selected mode. Each mode currently shows a
placeholder page. AI models are not implemented yet.
"""

import streamlit as st
import logging

logging.basicConfig(level=logging.INFO)


# Import mode placeholder pages from the modules package
from modules.blind_mode import show_blind_mode
from modules.deaf_mode import show_deaf_mode
from modules.non_speaking_mode import show_non_speaking_mode


def configure_page():
    """Configure Streamlit page settings (title, icon, layout)."""
    st.set_page_config(
        page_title="SenseBridge AI",
        page_icon="🌉",
        layout="centered",
        initial_sidebar_state="expanded",
    )



def show_welcome_page():
    """Display the welcome/home page with mode selection cards."""
    st.title("🌉 SenseBridge AI")
    st.subheader("An AI-Powered Multi-Accessibility Assistant")

    st.markdown("---")
    st.write("Choose an accessibility mode to get started:")

    # Three mode selection cards displayed side by side
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            "<div style='background:#2e7d32;color:white;padding:12px;border-radius:8px'>"
            "<h3>👁️ Blind Mode</h3><p>AI Vision Assistant</p>"
            "<p>Describe the world around you using AI vision.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("Open Blind Mode", key="btn_blind"):
            st.session_state["mode"] = "Blind Mode – AI Vision Assistant"
            st.rerun()

    with col2:
        st.markdown(
            "<div style='background:#1565c0;color:white;padding:12px;border-radius:8px'>"
            "<h3>👐 Deaf Mode</h3><p>Sign Language Assistant</p>"
            "<p>Translate sign language using AI.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("Open Deaf Mode", key="btn_deaf"):
            st.session_state["mode"] = "Deaf Mode – Sign Language Assistant"
            st.rerun()

    with col3:
        st.markdown(
            "<div style='background:#c62828;color:white;padding:12px;border-radius:8px'>"
            "<h3>💬 Non-Speaking Mode</h3><p>Communication Assistant</p>"
            "<p>Communicate using text and symbols.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("Open Non-Speaking Mode", key="btn_non_speaking"):
            st.session_state["mode"] = "Non-Speaking Mode – Communication Assistant"
            st.rerun()


def main():
    """Main application entry point.

    Sets up the page, handles sidebar navigation, and routes to
    the selected mode page.
    """
    configure_page()

    # Initialize session state for navigation if not already set
    if "mode" not in st.session_state:
        st.session_state["mode"] = "Welcome"


    # Sidebar navigation with a separate option for each mode
    st.sidebar.title("🧭 Navigation")
    mode_options = [
        "Welcome",
        "Blind Mode – AI Vision Assistant",
        "Deaf Mode – Sign Language Assistant",
        "Non-Speaking Mode – Communication Assistant",
    ]

    selected_mode = st.sidebar.radio(
        "Select a mode:",
        mode_options,
        index=mode_options.index(st.session_state["mode"]),
    )

    # Keep session state in sync with the sidebar selection

    st.session_state["mode"] = selected_mode

    # Reset Blind Mode welcome flag when leaving Blind Mode so welcome plays again on return
    if selected_mode != "Blind Mode – AI Vision Assistant":
        st.session_state["blind_welcome_announced"] = False

    # Route to the selected page
    if selected_mode == "Welcome":
        show_welcome_page()
    elif selected_mode == "Blind Mode – AI Vision Assistant":
        show_blind_mode()
    elif selected_mode == "Deaf Mode – Sign Language Assistant":
        show_deaf_mode()
    elif selected_mode == "Non-Speaking Mode – Communication Assistant":
        show_non_speaking_mode()


if __name__ == "__main__":
    main()