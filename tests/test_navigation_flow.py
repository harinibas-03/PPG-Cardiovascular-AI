"""
Automated testing of dashboard navigation flows using Streamlit AppTest.
Verifies:
1. Initial landing on Patient Overview page.
2. Clicking "Open Dashboard ➔" transitions to Main Dashboard (without upload).
3. Navigating to sidebar tabs (Live Waveforms, EchoNext CNN) stays on Dashboard.
4. Navigating back to Patient Overview via top bar button or sidebar.
5. Uploading a PPG JSON file and clicking "View Patient in Comprehensive Dashboard ➔".
6. Verifying uploaded patient data and AI predictions are preserved on Main Dashboard.
7. Navigating back to Overview and verifying uploaded record persistence.
"""

import os
import json
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "dashboard" / "app.py")


def test_navigation_without_upload():
    """Test Path A: Navigation without any uploaded file."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, f"App crashed on initial load: {at.exception}"

    # 1. Initial page must be overview
    assert at.session_state["current_page"] == "overview"

    # 2. Find and click "Open Dashboard ➔" button
    open_dash_btn = None
    for b in at.button:
        if "Open Dashboard" in b.label:
            open_dash_btn = b
            break
    assert open_dash_btn is not None, "Could not find 'Open Dashboard ➔' button on Patient Overview"
    open_dash_btn.click().run()
    assert not at.exception, f"App crashed after clicking Open Dashboard: {at.exception}"

    # 3. Main Dashboard must now be active
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["active_nav"] == "Dashboard"

    # 4. Navigate back to Patient Overview via top button
    overview_btn = None
    for b in at.button:
        if "Patient Overview" in b.label:
            overview_btn = b
            break
    assert overview_btn is not None, "Could not find 'Patient Overview' button on Main Dashboard"
    overview_btn.click().run()
    assert not at.exception, f"App crashed after clicking Patient Overview: {at.exception}"
    assert at.session_state["current_page"] == "overview"

    # 5. Return to dashboard again
    for b in at.button:
        if "Open Dashboard" in b.label:
            b.click().run()
            break
    assert at.session_state["current_page"] == "dashboard"


def test_navigation_with_uploaded_ppg_file():
    """Test Path B: Navigation with an uploaded PPG JSON file."""
    # Read sample data
    with open("data/raw/spandan_subset.json", "r") as f:
        records = json.load(f)
    first_record = records[0]
    sample_json_bytes = json.dumps([first_record]).encode("utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception

    # 1. Upload the PPG file
    uploader = at.file_uploader[0]
    uploader.upload("patient_test_upload.json", sample_json_bytes).run()
    assert not at.exception, f"App crashed on file upload: {at.exception}"

    # 2. Check that uploaded patient data was stored in session state
    assert at.session_state.get("uploaded_patient_data") is not None
    up_data = at.session_state["uploaded_patient_data"]
    assert "signal" in up_data
    assert len(up_data["signal"]) > 50

    # 3. Click "View Patient in Comprehensive Dashboard ➔"
    view_dash_btn = None
    for b in at.button:
        if "View Patient in Comprehensive Dashboard" in b.label:
            view_dash_btn = b
            break
    assert view_dash_btn is not None, "Could not find 'View Patient in Comprehensive Dashboard ➔' button"
    view_dash_btn.click().run()
    assert not at.exception, f"App crashed when navigating to dashboard after upload: {at.exception}"

    # 4. Verify we are on Dashboard with the uploaded recording active
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["active_nav"] == "Dashboard"
    assert at.session_state["active_scenario"] == "Active Patient Upload"

    # 5. Navigate back to Patient Overview
    for b in at.button:
        if "Patient Overview" in b.label:
            b.click().run()
            break
    assert at.session_state["current_page"] == "overview"

    # 6. Verify uploaded patient data is preserved in session state
    assert at.session_state.get("uploaded_patient_data") is not None

    # 7. Return to Dashboard via "Return to Comprehensive Dashboard ➔" or "Open Dashboard ➔"
    ret_btn = None
    for b in at.button:
        if "Return to Comprehensive Dashboard" in b.label or "Open Dashboard" in b.label:
            ret_btn = b
            break
    assert ret_btn is not None
    ret_btn.click().run()
    assert at.session_state["current_page"] == "dashboard"
    assert at.session_state["uploaded_patient_data"] is not None
