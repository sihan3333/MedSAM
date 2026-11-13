import importlib.util
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

APP = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location(
    "annotation_app",
    APP / "__init__.py",
    submodule_search_locations=[str(APP)],
)
module = importlib.util.module_from_spec(spec)
sys.modules["annotation_app"] = module
spec.loader.exec_module(module)

from annotation_app.db import Base
from annotation_app.models import Annotation, Export, Job, Prediction, Project, Task
from annotation_app.settings import Settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
config.set_main_option("sqlalchemy.url", Settings().database_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(url=Settings().database_url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = Settings().database_url
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
