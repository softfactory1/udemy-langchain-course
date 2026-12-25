from openinference.instrumentation import OITracer
from phoenix.otel import register

from settings import Settings


def get_tracer(name: str, project_name: str, verbose: bool = True) -> OITracer:
    tracer_provider = register(
        project_name=project_name,  # project name shown in Phoenix
        endpoint=Settings.PHOENIX_TRACES_ENDPOINT,  # OTLP over HTTP
        auto_instrument=Settings.PHOENIX_AUTO_INSTRUMENT,  # picks up openinference-instrumentation-langchain
        batch=True,
        verbose=verbose,
    )
    return tracer_provider.get_tracer(name)
