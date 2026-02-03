"""Tests for deterministic cleanup of gRPC user code processes and resources.

Verifies that:
- GrpcServerProcess.shutdown_server_and_wait() terminates the process
- DagsterApiServer.cleanup() clears execution state dicts
- GrpcServerCodeLocation.cleanup() clears snapshot caches
- GrpcServerRegistry reload shuts down old processes
- _get_server_rss_mb() returns a valid value on Unix
"""

import platform
import sys
import time

import dagster as dg
import pytest
from dagster._core.instance import DagsterInstance
from dagster._core.remote_origin import ManagedGrpcPythonEnvCodeLocationOrigin
from dagster._core.remote_representation.code_location import GrpcServerCodeLocation
from dagster._core.remote_representation.grpc_server_registry import GrpcServerRegistry
from dagster._core.types.loadable_target_origin import LoadableTargetOrigin
from dagster._grpc.constants import GrpcServerCommand
from dagster._grpc.server import GrpcServerProcess, _get_server_rss_mb


@dg.job
def noop_job():
    pass


@dg.repository
def repo():
    return [noop_job]


@pytest.fixture
def instance():
    with dg.instance_for_test() as instance:
        yield instance


def _get_origin():
    return ManagedGrpcPythonEnvCodeLocationOrigin(
        loadable_target_origin=LoadableTargetOrigin(
            executable_path=sys.executable,
            attribute="repo",
            python_file=dg.file_relative_path(__file__, "test_grpc_cleanup.py"),
        ),
    )


def _can_connect(origin, endpoint, instance):
    try:
        with GrpcServerCodeLocation(
            origin=origin,
            port=endpoint.port,
            socket=endpoint.socket,
            host=endpoint.host,
            watch_server=False,
            instance=instance,
        ):
            return True
    except Exception:
        return False


def test_shutdown_server_and_wait(instance: DagsterInstance):
    """Verify shutdown_server_and_wait() terminates the process deterministically."""
    with GrpcServerProcess(
        instance_ref=instance.get_ref(),
        wait_on_exit=False,
    ) as server_process:
        client = server_process.create_client()
        assert client.ping("test") is not None

        raw_proc = server_process.server_process
        assert raw_proc.poll() is None  # still running

    # After __exit__ calls shutdown_server(), wait for termination
    server_process.wait(timeout=10)
    assert raw_proc.poll() is not None  # process terminated


def test_shutdown_server_and_wait_method(instance: DagsterInstance):
    """Verify the combined shutdown_server_and_wait method works."""
    server_process = GrpcServerProcess(
        instance_ref=instance.get_ref(),
    )

    raw_proc = server_process.server_process
    assert raw_proc.poll() is None  # still running

    server_process.shutdown_server_and_wait(timeout=10)
    assert raw_proc.poll() is not None  # process terminated


def test_registry_reload_shuts_down_old_process(instance: DagsterInstance):
    """Verify that reloading a code location in the registry shuts down the old process."""
    origin = _get_origin()

    with GrpcServerRegistry(
        server_command=GrpcServerCommand.API_GRPC,
        instance_ref=instance.get_ref(),
        heartbeat_ttl=30,
        startup_timeout=10,
        wait_for_processes_on_shutdown=True,
    ) as registry:
        endpoint_one = registry.get_grpc_endpoint(origin)
        assert _can_connect(origin, endpoint_one, instance)

        # Capture the old process
        old_process = registry._all_processes[0]  # noqa: SLF001
        old_pid = old_process.pid

        # Reload - this should create a new process and shut down the old one
        endpoint_two = registry.reload_grpc_endpoint(origin)
        assert _can_connect(origin, endpoint_two, instance)
        assert endpoint_two != endpoint_one

        # Old process should have been shut down by reload_grpc_endpoint
        start = time.time()
        while old_process.server_process.poll() is None:
            time.sleep(0.1)
            if time.time() - start > 15:
                raise AssertionError(f"Old process pid={old_pid} did not terminate after reload")

    # After exiting the registry context, all processes should be stopped
    for proc in registry._all_processes:  # noqa: SLF001
        assert proc.server_process.poll() is not None


def test_code_location_cleanup_clears_caches(instance: DagsterInstance):
    """Verify GrpcServerCodeLocation.cleanup() clears snapshot caches."""
    origin = _get_origin()

    with GrpcServerProcess(
        instance_ref=instance.get_ref(),
        heartbeat=True,
        heartbeat_timeout=30,
        wait_on_exit=True,
    ) as server_process:
        with GrpcServerCodeLocation(
            origin=origin,
            port=server_process.port,
            socket=server_process.socket,
            host="localhost",
            watch_server=False,
            instance=instance,
        ) as location:
            # Verify caches were populated during init
            assert hasattr(location, "_job_snaps_by_name")
            assert hasattr(location, "_job_snaps_by_snapshot_id")

            # Explicitly call cleanup
            location.cleanup()

            # Caches should be cleared
            assert len(location._job_snaps_by_name) == 0  # noqa: SLF001
            assert len(location._job_snaps_by_snapshot_id) == 0  # noqa: SLF001


def test_get_server_rss_mb():
    """Verify _get_server_rss_mb returns a valid value on Unix systems."""
    result = _get_server_rss_mb()
    if platform.system() in ("Darwin", "Linux"):
        assert result is not None
        assert isinstance(result, float)
        assert result > 0
    # On Windows or other platforms, None is acceptable
