"""Things that more than one screen needs."""
import streamlit as st

from urlagents.session import Session


@st.cache_resource
def get_session() -> Session:
    """One session for the whole app. It survives a browser refresh while the agents are working."""
    return Session()


def new_session():
    """Reads config.yaml again and builds the agents anew. Files in the workspace stay."""
    get_session().stop()
    get_session.clear()
