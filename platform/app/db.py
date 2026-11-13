from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def make_engine(database_url: str):
    return create_engine(database_url)


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
