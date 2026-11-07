"""Draft-07 subset validator shared by benchmark and RSI tooling.

Supported keywords: type/const/enum/required/properties/items/
additionalProperties plus minLength/maxLength/pattern/minimum/minItems/maxItems,
and local `$ref` pointers (`#/definitions/...`). No external dependencies.
"""

from __future__ import annotations

import re


def _resolve_ref(root: dict, ref: str) -> dict:
    """Resolve a local JSON pointer (`#/a/b`); anything else is unsupported."""
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported $ref: {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def validate_document(value, schema: dict, path: str,
                      errors: list[str]) -> None:
    _validate(value, schema, path, errors, schema)


# `root` is the document the schema came from, needed to resolve `$ref`.
def _validate(value, schema: dict, path: str, errors: list[str],
              root: dict) -> None:
    if "$ref" in schema:
        # Draft-07 ignores keywords next to `$ref`, which makes a mistyped
        # constraint a silent no-op. Refuse it instead: an author who wants a
        # narrower type has to repeat the target (as the parity contract does
        # for its nullable `batch`).
        siblings = sorted(set(schema) - {"$ref", "description", "definitions"})
        if siblings:
            raise ValueError(f"$ref has ignored sibling keywords: {siblings}")
        _validate(value, _resolve_ref(root, schema["$ref"]), path, errors, root)
        return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: not in {schema['enum']}")
        return
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            errors.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
    types = schema.get("type")
    if types is not None:
        allowed = types if isinstance(types, list) else [types]
        matches = {
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
            "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "null": value is None,
        }
        if not any(matches.get(item, False) for item in allowed):
            errors.append(f"{path}: expected type {allowed}")
            return
    if isinstance(value, dict):
        if len(value) < schema.get("minProperties", 0):
            errors.append(
                f"{path}: fewer than {schema['minProperties']} properties")
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                errors.append(f"{path}: missing {key}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties")
        if additional is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}: unexpected {key}")
        elif isinstance(additional, dict):
            for key, item in value.items():
                if key not in properties:
                    _validate(item, additional, f"{path}.{key}", errors, root)
        for key, subschema in properties.items():
            if key in value:
                _validate(value[key], subschema, f"{path}.{key}", errors, root)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if schema.get("uniqueItems"):
            for index, item in enumerate(value):
                if item in value[:index]:
                    errors.append(f"{path}: duplicate item at {index}")
        if "items" in schema:
            for index, item in enumerate(value):
                _validate(item, schema["items"], f"{path}[{index}]", errors,
                          root)
