from litmus.telemetry import TelemetryTracker, get_peak_ram_mb


def test_telemetry_tracker_records_method_stats_and_memory():
    tracker = TelemetryTracker()
    result = tracker.measure("suggest", lambda x: x + 1, 41)
    assert result == 42
    tracker.record_call("suggest", 0.25)

    snap = tracker.summary()
    assert snap["methods"]["suggest"]["count"] == 2
    assert snap["methods"]["suggest"]["max_seconds"] >= 0.25
    assert snap["peak_ram_mb"] >= get_peak_ram_mb() * 0.5
    assert snap["peak_vram_mb"] >= 0.0
