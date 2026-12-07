from abc import ABC
from typing import Generic, TypeVar

TYPE_GRAPH = TypeVar("TYPE_GRAPH")


class QAPredictor(ABC, Generic[TYPE_GRAPH]):
    pass
