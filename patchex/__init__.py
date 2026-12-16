"""PatchEX: enzyme optimum prediction (Topt / pHopt) with conserved-site inference, damage warning and residue attribution."""
__version__ = "1.0.0"
def __getattr__(name):
    if name == "PatchEX":
        from .model import PatchEX; return PatchEX
    raise AttributeError(name)
