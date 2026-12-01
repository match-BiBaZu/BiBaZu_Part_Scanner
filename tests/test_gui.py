import time

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from bibazu_part_scanner.gui import ScannerWindow
from bibazu_part_scanner.session import Session


def wait_for(app, condition, timeout=10):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError("The desktop scanner did not reach the expected state.")
        app.processEvents()
        time.sleep(0.01)


def test_replay_captures_displayed_frame_and_placement(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    inputs = tmp_path / "input"
    inputs.mkdir()
    first = np.full((240, 320, 3), (10, 30, 60), dtype=np.uint8)
    second = np.full((240, 320, 3), (90, 20, 40), dtype=np.uint8)
    assert cv2.imwrite(str(inputs / "001.png"), first)
    assert cv2.imwrite(str(inputs / "002.png"), second)
    session = Session.create(tmp_path / "scan", "Testteil")
    top = session.groups[0]["id"]
    bottom = session.add_group("Unterseite")

    window = ScannerWindow(replay=inputs)
    window.show()
    try:
        window._select_session(session)
        window.group_list.setCurrentIndex(window.group_list.findData(top))
        wait_for(app, lambda: window.capture_button.isEnabled())
        window.capture_button.click()
        wait_for(app, lambda: window.job is None and len(session.frames) == 1)

        window.group_list.setCurrentIndex(window.group_list.findData(bottom))
        window.next_button.click()
        wait_for(app, lambda: window.capture_button.isEnabled())
        window.capture_button.click()
        wait_for(app, lambda: window.job is None and len(session.frames) == 2)
        window.review_button.click()
        wait_for(app, lambda: window._reviewing)
        assert not window.capture_button.isEnabled()
        window.reject_button.click()
        wait_for(app, lambda: window.job is None and session.frames[1]["rejected"])

        saved = Session.open(session.path).frames
        assert [record["group_id"] for record in saved] == [top, bottom]
        assert [record["metadata"]["source_file"] for record in saved] == ["001.png", "002.png"]
        assert [record["T_camera_from_board"] for record in saved] == [None, None]
        assert saved[1]["rejected"]
        for record, expected in zip(saved, (first, second), strict=True):
            np.testing.assert_array_equal(cv2.imread(str(session.path / record["image"])), expected)
    finally:
        window.close()
        wait_for(app, lambda: window.reader is None and window.job is None)
