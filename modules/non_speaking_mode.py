"""
Non-Speaking Mode module - Communication Assistant.

Lets the user type a message and hear it spoken, pick a quick phrase
from a category, and replay recent messages.
"""

import streamlit as st

from utils.speech import speak
from scripts.phrases import PHRASES


def add_message(text):
    """Store a spoken text in the history, keeping only the last 10."""
    messages = st.session_state["non_speaking_messages"]
    messages.append(text)
    st.session_state["non_speaking_messages"] = messages[-10:]


def show_non_speaking_mode():
    """Display the Non-Speaking Mode page."""
    st.title("💬 Non-Speaking Mode")
    st.subheader("Communication Assistant")

    if "non_speaking_messages" not in st.session_state:
        st.session_state["non_speaking_messages"] = []
    if "non_speaking_category" not in st.session_state:
        st.session_state["non_speaking_category"] = None

    # --- Speak section ---
    st.markdown("### 🔊 Speak Text")
    user_text = st.text_area(
        "Type a message:",
        height=100,
        placeholder="Type your message here...",
        key="non_speaking_input",
    )
    if st.button("🔊 Speak aloud", type="primary"):
        if not user_text.strip():
            st.warning("Please type a message before speaking.")
        else:
            speak(user_text.strip(), interrupt=False)
            add_message(user_text.strip())

    col_clear, col_repeat = st.columns(2)
    with col_clear:
        if st.button("Clear"):
            st.session_state["non_speaking_input"] = ""
            st.rerun()
    with col_repeat:
        if st.button("Repeat"):
            if st.session_state["non_speaking_messages"]:
                speak(st.session_state["non_speaking_messages"][-1], interrupt=True)

    # --- Quick phrases ---
    st.markdown("### 📋 Quick Phrases")
    quick = ["Hello", "Thank you", "Help", "Yes", "No", "Please"]
    qcols = st.columns(3)
    for i, phrase in enumerate(quick):
        with qcols[i % 3]:
            if st.button(phrase, key=f"quick_{i}"):
                speak(phrase, interrupt=False)
                add_message(phrase)
    categories = list(PHRASES.keys())
    cols = st.columns(len(categories))
    for i, category in enumerate(categories):
        with cols[i]:
            if st.button(category, key=f"category_{i}"):
                st.session_state["non_speaking_category"] = category

    selected = st.session_state["non_speaking_category"]
    if selected:
        sel_idx = categories.index(selected)
        st.write(f"Tap a phrase in **{selected}** to speak it:")
        for j, phrase in enumerate(PHRASES[selected]):
            if st.button(phrase, key=f"phrase_{sel_idx}_{j}"):
                speak(phrase, interrupt=False)
                add_message(phrase)

    # --- Recent messages ---
    st.markdown("### 📝 Recent Messages")
    messages = st.session_state["non_speaking_messages"]
    if not messages:
        st.info("No messages yet.")
    for k, msg in enumerate(reversed(messages)):
        col_text, col_replay = st.columns([4, 1])
        with col_text:
            st.write(msg)
        with col_replay:
            if st.button("🔊", key=f"replay_{k}"):
                speak(msg, interrupt=True)

    # --- Go back ---
    if st.button("Go back to Home"):
        st.session_state["mode"] = "Welcome"
        st.rerun()