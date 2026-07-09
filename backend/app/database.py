from __future__ import annotations

from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine, select

from .models import AlertRecord, Person, SystemSetting


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
AVATAR_DIR = STORAGE_DIR / "avatars"
SCREENSHOT_DIR = STORAGE_DIR / "screenshots"
DB_PATH = DATA_DIR / "classfocus.db"

for folder in (DATA_DIR, STORAGE_DIR, AVATAR_DIR, SCREENSHOT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

from sqlalchemy import event as _sa_event

engine = create_engine(
    f"sqlite:///{DB_PATH.as_posix()}",
    connect_args={"check_same_thread": False, "timeout": 30},
)


@_sa_event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.close()


def get_session():
    with Session(engine) as session:
        yield session


def init_db() -> None:
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        setting = session.exec(select(SystemSetting)).first()
        if setting is None:
            session.add(SystemSetting())
        session.commit()
        cleanup_demo_data(session)
        session.commit()


def get_settings(session: Session) -> SystemSetting:
    setting = session.exec(select(SystemSetting)).first()
    if setting is None:
        setting = SystemSetting()
        session.add(setting)
        session.commit()
        session.refresh(setting)
    return setting


def cleanup_demo_data(session: Session) -> None:
    setting = session.exec(select(SystemSetting)).first()
    if setting and setting.camera_source == "demo":
        setting.camera_source = ""
        session.add(setting)

        for alert in session.exec(select(AlertRecord)).all():
            session.delete(alert)

    people = session.exec(select(Person)).all()
    demo_codes = {"T001", "S001", "S002", "S003"}
    if people and len(people) <= 4 and {person.code for person in people} == demo_codes:
        if all(not person.avatar_path for person in people):
            for person in people:
                session.delete(person)


def purge_alerts(session: Session, limit: int = 100) -> None:
    alerts = session.exec(select(AlertRecord).order_by(AlertRecord.happened_at.desc())).all()
    if len(alerts) <= limit:
        return

    for alert in alerts[limit:]:
        session.delete(alert)
    session.commit()
