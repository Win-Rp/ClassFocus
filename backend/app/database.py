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
    ensure_schema_columns()

    with Session(engine) as session:
        setting = session.exec(select(SystemSetting)).first()
        if setting is None:
            session.add(SystemSetting())
        session.commit()
        cleanup_demo_data(session)
        session.commit()


def ensure_schema_columns() -> None:
    """Add newly introduced settings columns to an existing SQLite database.

    SQLModel/SQLAlchemy's create_all creates missing tables but intentionally
    does not alter existing tables. The project is commonly deployed with a
    persistent SQLite file, so we keep a tiny idempotent migration here for the
    operational settings that drive the new alert state machine.
    """
    additions = {
        "focus_low_duration_seconds": "INTEGER NOT NULL DEFAULT 20",
        "face_missing_grace_seconds": "INTEGER NOT NULL DEFAULT 20",
        "unauthorized_confirm_seconds": "INTEGER NOT NULL DEFAULT 5",
        "unauthorized_min_hits": "INTEGER NOT NULL DEFAULT 4",
        "class_schedule_enabled": "BOOLEAN NOT NULL DEFAULT 0",
        "class_start_time": "VARCHAR NOT NULL DEFAULT '08:00'",
        "class_end_time": "VARCHAR NOT NULL DEFAULT '18:00'",
    }

    with engine.begin() as connection:
        existing = {
            row[1]
            for row in connection.exec_driver_sql("PRAGMA table_info(systemsetting)").fetchall()
        }
        for column, ddl in additions.items():
            if column not in existing:
                connection.exec_driver_sql(f"ALTER TABLE systemsetting ADD COLUMN {column} {ddl}")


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
