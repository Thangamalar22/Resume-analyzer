"""Optional multi-recruiter auth using streamlit-authenticator."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
import yaml
from yaml.loader import SafeLoader

CONFIG_PATH = Path("auth_config.yaml")


def is_enabled() -> bool:
    return os.getenv("TALENTMATCH_AUTH_ENABLED", "false").lower() == "true"


def _default_config() -> dict:
    """First-boot default — user: admin / pass: admin123 (CHANGE IN PROD)."""
    import streamlit_authenticator as stauth
    hashed = stauth.Hasher(["admin123"]).generate()[0]
    return {
        "credentials": {
            "usernames": {
                "admin": {
                    "email": "admin@example.com",
                    "name": "Admin",
                    "password": hashed,
                }
            }
        },
        "cookie": {
            "name": "talentmatch_auth",
            "key": os.getenv("TALENTMATCH_COOKIE_KEY", "please_change_me"),
            "expiry_days": 7,
        },
        "preauthorized": {"emails": []},
    }


def _load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return yaml.load(f, Loader=SafeLoader)
    cfg = _default_config()
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(cfg, f)
    return cfg


def login_gate():
    """Call this at top of app.py. Blocks page render until logged in."""
    if not is_enabled():
        return "public", "Public"

    import streamlit_authenticator as stauth
    cfg = _load_config()
    authenticator = stauth.Authenticate(
        cfg["credentials"],
        cfg["cookie"]["name"],
        cfg["cookie"]["key"],
        cfg["cookie"]["expiry_days"],
    )
    name, auth_status, username = authenticator.login(location="main")
    if auth_status is False:
        st.error("Invalid username / password")
        st.stop()
    if auth_status is None:
        st.info("Please log in to continue. (Default: admin / admin123)")
        st.stop()

    with st.sidebar:
        st.markdown(f"👤 **{name}**")
        authenticator.logout("Logout", "sidebar")

    return username, name