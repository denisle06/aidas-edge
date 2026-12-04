from __future__ import annotations

from app.services.telemetry.simulator import Route, SimulatorSource


def test_simulator_emits_immediate_zero_then_paced_live_samples(route_file):
    source = SimulatorSource(Route.load(route_file), 0.03, 0.09, 60)
    source.start()
    try:
        first = source.read(0.2)
        second = source.read(0.2)
    finally:
        source.stop()

    assert first is not None and first.speed_kmh == 0.0
    assert second is not None and second.ts > first.ts
    assert second.source == "simulator"
    assert 0 <= second.heading < 360
    assert (second.lat, second.lon) != (first.lat, first.lon)


def test_simulator_timeout_returns_none_without_generating_burst(route_file):
    source = SimulatorSource(Route.load(route_file), 0.2, 0.6, 60)
    source.start()
    try:
        assert source.read(0.1) is not None
        assert source.read(0.01) is None
    finally:
        source.stop()
