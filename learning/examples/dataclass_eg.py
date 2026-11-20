from dataclasses import dataclass, field


@dataclass
class RetroShip:
    name: str
    shield: int = 100
    upgrades: list[str] = field(default_factory=list)


print()

# Auto-generated __init__
s1 = RetroShip("Viper")
s2 = RetroShip("Viper")
s3 = RetroShip("Other", upgrades=["Nuclear Thrusters", "90% speed of light"])

# Auto-generated __repr__
print(f"{s1 = }")  # RetroShip(name='Viper', shield=100, upgrades=[])
print(f"{s3 = }")
print(f"{s3.upgrades = }")
print()

# Auto-generated __eq__ (value-based equality)
print(f"{s1 == s2 = }")  # True
print(f"{s1 == s3 = }")  # False
print()

# Isolated mutable lists
s1.upgrades.append("Laser Cannon")
print(f"{s1.upgrades = }")  # [] (untouched)
print(f"{s2.upgrades = }")  # [] (untouched)
