# Phase 1: Real-Time Python Mechanics & State Design

## Goal
- Complete all the atoms in  

## What I built
- Nothing yet

## What actually clicked
- **`@dataclass`:** This is most useful when we use some data object. For it we have to write the `__init__`, `__repr__` and `__eq__` (comparing objects) method ourselves. This can become tedious and can also result in some error (due to human involvement). So `@dataclass` helps us to simply define what the data variable are, and it implements the mentioned methods automatically.
  ```python
  @dataclass
  class RetroShip:
      name: str
      shield: int = 100
      upgrades: list[str] = field(default_factory=list)
  ```

- **``:** 

- **``:** 

- **``:** 

- **``:** 

- **``:** 

- **``:** 


## What I struggled with
- Nothing yet

## Open questions / revisit later
- None