from sqlalchemy import Column
from sqlalchemy import String
from sqlalchemy import Integer
from sqlalchemy import Float
from sqlalchemy import Boolean
from sqlalchemy import BigInteger

from database import Base

class RateLimit(Base):
    __tablename__ = "rate_limits"

    # id = Column(Integer, primary_key=True, index=True)
    # key = Column(String, index=True)
    # request_time = Column(BigInteger, index=True)

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String, index=True)
    request_time = Column(BigInteger, index=True)
    
class CacheEntry(Base):
    __tablename__ = "cache_entries"

    # id = Column(Integer, primary_key=True, index=True)
    # key = Column(String, index=True)
    # prompt = Column(String)
    # embedding = Column(String)
    # response = Column(String)

    id = Column(Integer, primary_key=True, index=True)
    key = Column(String, index=True)
    prompt = Column(String)
    embedding = Column(String)
    response = Column(String)

class RequestLog(Base):

    __tablename__ = "request_logs"

    id = Column(
        String,
        primary_key=True
    )

    virtual_key = Column(
        String,
        nullable=False
    )

    requested_model = Column(
        String,
        nullable=False
    )

    upstream_provider = Column(
        String,
        nullable=False
    )

    status = Column(
        Integer,
        nullable=False
    )

    prompt_tokens = Column(
        Integer,
        nullable=False
    )

    completion_tokens = Column(
        Integer,
        nullable=False
    )

    cost_usd = Column(
        Float,
        nullable=False
    )

    fallback = Column(
        Boolean,
        default=False
    )

    created_at = Column(
        BigInteger,
        nullable=False
    )