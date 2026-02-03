import string
import time

import dagster as dg


@dg.op
def do_something():
    return 1


@dg.op
def do_input(x):
    return x


@dg.job(name="foo")
def foo_job():
    do_input(do_something())


baz_partitions = dg.StaticPartitionsDefinition(list(string.ascii_lowercase))

baz_config = dg.PartitionedConfig(
    partitions_def=baz_partitions,
    run_config_for_partition_key_fn=lambda key: {
        "ops": {"do_input": {"inputs": {"x": {"value": key}}}}
    },
    tags_for_partition_key_fn=lambda _key: {"foo": "bar"},
)


@dg.job(name="baz", description="Not much tbh", partitions_def=baz_partitions, config=baz_config)
def baz_job():
    do_input()


def define_foo_job():
    return foo_job


@dg.job(name="bar")
def bar_job():
    @dg.usable_as_dagster_type(name="InputTypeWithoutHydration")
    class InputTypeWithoutHydration(int):
        pass

    @dg.op(out=dg.Out(InputTypeWithoutHydration))
    def one(_):
        return 1

    @dg.op(
        ins={"some_input": dg.In(InputTypeWithoutHydration)},
        out=dg.Out(dg.Int),
    )
    def fail_subset(_, some_input):
        return some_input

    fail_subset(one())


def define_bar_schedules():
    return {
        "foo_schedule": dg.ScheduleDefinition(
            "foo_schedule",
            cron_schedule="* * * * *",
            job_name="foo",
            run_config={},
        )
    }


@dg.sensor(job_name="bar")
def slow_sensor(_):
    time.sleep(5)
    yield dg.SkipReason("Oops fell asleep")


def error_partition_fn():
    raise Exception("womp womp")


def error_partition_config_fn():
    raise Exception("womp womp")


def error_partition_tags_fn(_partition):
    raise Exception("womp womp")


@dg.op
def long_running_op():
    time.sleep(2)
    return 1


@dg.job(name="long_running_job")
def long_running_job():
    long_running_op()


@dg.op
def failing_op():
    raise Exception("boom")


@dg.job(name="failing_job")
def failing_job():
    failing_op()


@dg.repository
def bar_repo():
    return {
        "jobs": {
            "foo": define_foo_job,
            "bar": lambda: bar_job,
            "baz": lambda: baz_job,
            "long_running_job": lambda: long_running_job,
            "failing_job": lambda: failing_job,
        },
        "schedules": define_bar_schedules(),
        "sensors": {
            "slow_sensor": lambda: slow_sensor,
        },
    }
