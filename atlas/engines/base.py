from abc import ABC, abstractmethod
from atlas.models import Quote, Signal

class SignalEngine(ABC):
    name = "base"
    @abstractmethod
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        raise NotImplementedError
