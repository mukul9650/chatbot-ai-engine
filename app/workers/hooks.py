"""Task lifecycle (logging, tenant context)."""

from celery import signals


@signals.task_prerun.connect
def task_prerun(sender, task_id, task, args, kwargs, **extra):
    pass  # TODO: set tenant_id in context for logging


@signals.task_postrun.connect
def task_postrun(sender, task_id, task, args, kwargs, retval, state, **extra):
    pass
