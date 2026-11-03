"""Typed, immutable business semantics; database structure lives in the catalog."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class AliasDefinition:
    aliases: tuple[str, ...] = ()
    description: str = ""
    optional: bool = False


@dataclass(frozen=True)
class FilterDefinition:
    column: str
    operator: str
    value: Any


@dataclass(frozen=True)
class MetricFormula:
    type: str
    expression: str = ""
    numerator: str = ""
    denominator: str = ""


@dataclass(frozen=True)
class MetricDefinition:
    id: str
    aliases: tuple[str, ...]
    description: str
    formula: MetricFormula
    grain: str
    required_columns: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    default_filters: tuple[FilterDefinition, ...] = ()


@dataclass(frozen=True)
class DimensionDefinition:
    id: str
    field: str
    aliases: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class BusinessRule:
    id: str
    aliases: tuple[str, ...]
    description: str
    filters: tuple[FilterDefinition, ...]


@dataclass(frozen=True)
class SemanticLayer:
    source: Path
    tables: Mapping[str, AliasDefinition] = field(default_factory=dict)
    fields: Mapping[str, AliasDefinition] = field(default_factory=dict)
    metrics: Mapping[str, MetricDefinition] = field(default_factory=dict)
    dimensions: Mapping[str, DimensionDefinition] = field(default_factory=dict)
    business_rules: Mapping[str, BusinessRule] = field(default_factory=dict)
