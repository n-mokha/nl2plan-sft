from __future__ import annotations

from enum import Enum
from typing import Optional, Union

from pydantic import BaseModel, Field, model_validator


class ToolType(str, Enum):
    SQL = "SQL"
    REST_API = "REST_API"


class HTTPMethod(str, Enum):
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    DELETE = "DELETE"


class SQLCall(BaseModel):
    query: str = Field(..., description="Raw SQL query string to execute")
    database_name: str = Field(..., description="Target database identifier")


class RESTAPICall(BaseModel):
    service_name: str = Field(..., description="Logical microservice name (e.g. crm_service)")
    endpoint: str = Field(..., description="Relative path including path params (e.g. /users/{id})")
    method: HTTPMethod
    headers: Optional[dict[str, str]] = Field(default=None)
    parameters: dict = Field(..., description="Query params for GET; request body for POST/PUT")


class Step(BaseModel):
    step_number: int = Field(..., ge=1)
    tool_type: ToolType
    call: Union[SQLCall, RESTAPICall]

    @model_validator(mode="after")
    def call_matches_tool_type(self) -> "Step":
        if self.tool_type == ToolType.SQL and not isinstance(self.call, SQLCall):
            raise ValueError("tool_type SQL requires a SQLCall payload")
        if self.tool_type == ToolType.REST_API and not isinstance(self.call, RESTAPICall):
            raise ValueError("tool_type REST_API requires a RESTAPICall payload")
        return self

    model_config = {"use_enum_values": True}


class ExecutionPlan(BaseModel):
    steps: list[Step] = Field(..., min_length=1)

    model_config = {"use_enum_values": True}
