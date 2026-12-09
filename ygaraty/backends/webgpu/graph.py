"""Unified ShapeTape, Node, Input, and Task contracts shared with ygaraty.compiler."""

from ygaraty.compiler.shapes import ShapeTape
from ygaraty.compiler.tape import Node
from ygaraty.compiler.tasks import Input, Task

__all__ = ["Input", "Node", "ShapeTape", "Task"]
