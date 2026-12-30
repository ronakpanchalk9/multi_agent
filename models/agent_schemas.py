from pydantic import BaseModel
from langchain_core.messages import AnyMessage
from typing import Literal

class webber_agent_schema(BaseModel):
    messages: list[AnyMessage]

class DataLakeDevAgent_Schema(BaseModel):
    messages: list[AnyMessage]

class InsightAnalystAgent_Schema(BaseModel):
    messages: list[AnyMessage]

class MainAgent_Schema(BaseModel):
    messages: list[AnyMessage]
    route: Literal["datalake", "analyst", "web", "pseudo"]  