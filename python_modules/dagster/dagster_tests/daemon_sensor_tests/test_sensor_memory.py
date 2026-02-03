"""Tests for memory stability in daemon processes.

Verifies that cleanup mechanisms prevent unbounded memory growth in:
- Sensor tick futures dict
- DefaultRunLauncher._run_ids set
- Instance event subscribers dict
- Instance event buffer and dispose() cleanup
- Daemon memory metrics logging
"""

import logging
import platform
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

if TYPE_CHECKING:
    from concurrent.futures import Future

import pytest
from dagster._core.events import DagsterEvent, DagsterEventType
from dagster._core.events.log import EventLogEntry
from dagster._core.launcher.default_run_launcher import DefaultRunLauncher
from dagster._core.test_utils import (
    SingleThreadPoolExecutor,
    create_test_daemon_workspace_context,
    instance_for_test,
    wait_for_futures,
)
from dagster._daemon import get_default_daemon_logger
from dagster._daemon.daemon import _get_daemon_peak_rss_mb
from dagster._daemon.sensor import execute_sensor_iteration

from dagster_tests.daemon_sensor_tests.conftest import create_workspace_load_target


@pytest.fixture(name="instance")
def instance_fixture():
    with instance_for_test(
        overrides={
            "run_launcher": {
                "module": "dagster._core.test_utils",
                "class": "MockedRunLauncher",
            }
        },
        synchronous_run_coordinator=True,
    ) as instance:
        yield instance


@pytest.fixture(name="workspace_context")
def workspace_context_fixture(instance):
    with create_test_daemon_workspace_context(
        workspace_load_target=create_workspace_load_target(),
        instance=instance,
    ) as workspace:
        yield workspace


def test_sensor_futures_cleanup_on_completion(instance, workspace_context):
    """Verify that completed sensor tick futures are cleaned up between iterations."""
    logger = get_default_daemon_logger("SensorDaemon")

    with SingleThreadPoolExecutor() as executor:
        sensor_tick_futures: dict[str, Future] = {}

        # Run multiple iterations — each should clean up completed futures
        for _ in range(5):
            list(
                execute_sensor_iteration(
                    workspace_context,
                    logger,
                    threadpool_executor=executor,
                    submit_threadpool_executor=None,
                    sensor_tick_futures=sensor_tick_futures,
                )
            )
            wait_for_futures(sensor_tick_futures)

        # After all futures have completed and a final iteration runs cleanup,
        # run one more iteration to trigger the cleanup of done futures
        list(
            execute_sensor_iteration(
                workspace_context,
                logger,
                threadpool_executor=executor,
                submit_threadpool_executor=None,
                sensor_tick_futures=sensor_tick_futures,
            )
        )
        wait_for_futures(sensor_tick_futures)

        # Completed futures should have been cleaned up. Any remaining should
        # be in-flight (not done).
        for selector_id, future in sensor_tick_futures.items():
            assert not future.done(), f"Completed future for {selector_id} was not cleaned up"


def test_run_ids_cleaned_after_join(instance):
    """Verify DefaultRunLauncher._run_ids doesn't grow unboundedly after join()."""
    launcher = DefaultRunLauncher()
    launcher.register_instance(instance)

    # Simulate adding run IDs for runs that are already finished
    # (get_run_by_id returns None for unknown IDs, which counts as "finished")
    for i in range(100):
        launcher._run_ids.add(f"fake_run_{i}")  # noqa: SLF001

    assert len(launcher._run_ids) == 100  # noqa: SLF001

    # join() should prune all IDs since none of these runs exist
    launcher.join(timeout=5)

    assert len(launcher._run_ids) == 0  # noqa: SLF001


def test_run_ids_cleared_on_dispose(instance):
    """Verify DefaultRunLauncher.dispose() clears _run_ids."""
    launcher = DefaultRunLauncher()
    launcher.register_instance(instance)

    for i in range(50):
        launcher._run_ids.add(f"fake_run_{i}")  # noqa: SLF001

    launcher.dispose()
    assert len(launcher._run_ids) == 0  # noqa: SLF001


def test_subscribers_cleaned_on_terminal_event(instance):
    """Verify event subscribers are removed when run reaches terminal status."""
    run_id = "test_run_001"
    callback = MagicMock()

    # Add a subscriber for a run
    instance.add_event_listener(run_id, callback)
    assert run_id in instance._subscribers  # noqa: SLF001
    assert len(instance._subscribers[run_id]) == 1  # noqa: SLF001

    # Simulate a terminal event (RUN_SUCCESS)
    terminal_event = EventLogEntry(
        error_info=None,
        level=logging.INFO,
        user_message="",
        run_id=run_id,
        timestamp=1.0,
        dagster_event=DagsterEvent(
            event_type_value=DagsterEventType.RUN_SUCCESS.value,
            job_name="test_job",
        ),
    )
    instance.handle_new_event(terminal_event)

    # Subscriber should have been called
    callback.assert_called_once_with(terminal_event)

    # Subscriber should have been cleaned up after terminal event
    assert run_id not in instance._subscribers  # noqa: SLF001


def test_subscribers_not_cleaned_on_non_terminal_event(instance):
    """Verify event subscribers persist for non-terminal events."""
    run_id = "test_run_002"
    callback = MagicMock()

    instance.add_event_listener(run_id, callback)

    # Simulate a non-terminal job event (RUN_START)
    non_terminal_event = EventLogEntry(
        error_info=None,
        level=logging.INFO,
        user_message="",
        run_id=run_id,
        timestamp=1.0,
        dagster_event=DagsterEvent(
            event_type_value=DagsterEventType.RUN_START.value,
            job_name="test_job",
        ),
    )
    instance.handle_new_event(non_terminal_event)

    # Subscriber should still be present
    assert run_id in instance._subscribers  # noqa: SLF001


def test_instance_dispose_clears_subscribers_and_buffer(instance):
    """Verify instance.dispose() clears subscribers and event buffer."""
    # Add some subscribers
    instance._subscribers["run_1"].append(lambda e: None)  # noqa: SLF001
    instance._subscribers["run_2"].append(lambda e: None)  # noqa: SLF001

    # Add some event buffer entries
    instance._event_buffer["run_1"].append("fake_event")  # noqa: SLF001
    instance._event_buffer["run_2"].append("fake_event")  # noqa: SLF001

    assert len(instance._subscribers) == 2  # noqa: SLF001
    assert len(instance._event_buffer) == 2  # noqa: SLF001

    instance.dispose()

    assert len(instance._subscribers) == 0  # noqa: SLF001
    assert len(instance._event_buffer) == 0  # noqa: SLF001


def test_daemon_peak_rss_mb_returns_value():
    """Verify _get_daemon_peak_rss_mb returns a positive float on Unix systems."""
    result = _get_daemon_peak_rss_mb()
    if platform.system() in ("Darwin", "Linux"):
        assert result is not None
        assert isinstance(result, float)
        assert result > 0
    # On Windows or other platforms, None is acceptable


def test_daemon_peak_rss_mb_handles_import_error():
    """Verify _get_daemon_peak_rss_mb returns None when resource module unavailable."""
    with patch.dict("sys.modules", {"resource": None}):
        # Should gracefully return None, not raise
        assert _get_daemon_peak_rss_mb() is None
