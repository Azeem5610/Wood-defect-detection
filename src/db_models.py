"""Database models for inspection history and detections."""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, String, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class Inspection(Base):
    __tablename__ = "inspections"
    __table_args__ = (Index("ix_inspections_created_at", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    original_image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    annotated_image_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    original_image_bytes: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    annotated_image_bytes: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    is_sample: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Detection.id",
    )


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_inspection_id", "inspection_id"),
        Index("ix_detections_class_name", "class_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inspection_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("inspections.id", ondelete="CASCADE"),
        nullable=False,
    )
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)

    inspection: Mapped[Inspection] = relationship(back_populates="detections")
