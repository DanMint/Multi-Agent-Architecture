from fastmcp import FastMCP
from typing import Literal, Any
import statistics
import math

mcp = FastMCP("Analysis Agent Tools")

MAX_DATASET_SIZE = 10_000

def is_valid_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_dataset(data: list[float]) -> None:
    if not data:
        raise ValueError("Dataset cannot be empty.")

    if len(data) > MAX_DATASET_SIZE:
        raise ValueError("Dataset exceeds maximum size.")

    if not all(is_valid_number(value) for value in data):
        raise ValueError("Dataset contains invalid numerical values.")


def compute_statistics(data: list[float]) -> dict:
    validate_dataset(data)

    result = {
        "count": len(data),
        "sum": sum(data),
        "mean": statistics.mean(data),
        "median": statistics.median(data),
        "minimum": min(data),
        "maximum": max(data),
        "range": max(data) - min(data),
        "variance": statistics.pvariance(data),
        "standard_deviation": statistics.pstdev(data)
    }

    if not all(is_valid_number(value) for value in result.values()):
        raise ValueError("Statistical result exceeds numerical limits.")

    return result


# =====================================================
# Calculator Tool
# =====================================================

@mcp.tool
def calculate(
    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide",
        "percentage",
        "percentage_change"
    ], a: float, b: float) -> dict:
    """
    Performs a mathematical calculation using two numbers.

    Operations:
        add: a + b
        subtract: a - b
        multiply: a * b
        divide: a / b
        percentage: (a / b) * 100
        percentage_change: ((b - a) / a) * 100

    For percentage_change, a is the original value
    and b is the new value.
    """

    print("-----------USING CALCULATOR TOOL-----------")

    if not is_valid_number(a) or not is_valid_number(b):
        return {"error": "Inputs must be finite numbers."}

    if operation == "add":
        result = a + b

    elif operation == "subtract":
        result = a - b

    elif operation == "multiply":
        result = a * b

    elif operation == "divide":
        if b == 0:
            return {"error": "Division by zero."}

        result = a / b

    elif operation == "percentage":
        if b == 0:
            return {"error": "Division by zero."}

        result = (a / b) * 100

    elif operation == "percentage_change":
        if a == 0:
            return {
                "error": "Original value cannot be zero."
            }

        result = ((b - a) / a) * 100

    else:
        return {"error": "Unsupported operation."}

    if not is_valid_number(result):
        return {"error": "Result exceeds numerical limits."}

    return {
        "operation": operation,
        "a": a,
        "b": b,
        "result": result
    }


# =====================================================
# Statistical Analysis Tool
# =====================================================

@mcp.tool
def statistical_analysis(data: list[float]) -> dict:
    """
    Calculates descriptive statistics for a numerical
    dataset.

    Returns:
        - Count
        - Sum
        - Mean
        - Median
        - Minimum
        - Maximum
        - Range
        - Population variance
        - Population standard deviation
    """

    print("-----------USING STATISTICAL ANALYSIS TOOL-----------")

    try:
        return compute_statistics(data)

    except (ValueError, OverflowError) as error:
        return {"error": str(error)}


# =====================================================
# Dataset Comparison Tool
# =====================================================

@mcp.tool
def compare_datasets(
    dataset_a: list[float],
    dataset_b: list[float]
) -> dict:
    """
    Compares two numerical datasets using descriptive
    statistics.

    Dataset A is treated as the baseline.
    Dataset B is treated as the comparison dataset.

    Both datasets should represent comparable quantities
    measured using compatible units.
    """

    print("-----------USING DATASET COMPARISON TOOL-----------")

    try:
        stats_a = compute_statistics(dataset_a)
        stats_b = compute_statistics(dataset_b)

    except (ValueError, OverflowError) as error:
        return {"error": str(error)}

    mean_a = stats_a["mean"]
    mean_b = stats_b["mean"]

    mean_difference = mean_b - mean_a

    mean_percentage_change = None

    if mean_a != 0:
        mean_percentage_change = (
            (mean_b - mean_a) / mean_a
        ) * 100

    comparison = {
        "mean_difference": mean_difference,
        "mean_percentage_change": mean_percentage_change,
        "median_difference": (
            stats_b["median"] - stats_a["median"]
        ),
        "standard_deviation_difference": (
            stats_b["standard_deviation"]
            - stats_a["standard_deviation"]
        ),
        "minimum_difference": (
            stats_b["minimum"] - stats_a["minimum"]
        ),
        "maximum_difference": (
            stats_b["maximum"] - stats_a["maximum"]
        )
    }

    if not all(
        value is None or is_valid_number(value)
        for value in comparison.values()
    ):
        return {"error": "Comparison exceeds numerical limits."}

    return {
        "dataset_a": stats_a,
        "dataset_b": stats_b,
        "comparison": comparison
    }


# =====================================================
# Data Validation Tool
# =====================================================

@mcp.tool
def validate_data(records: list[dict[str, Any]], required_fields: list[str], numeric_fields: list[str]) -> dict:
    """
    Validates a collection of structured data records.

    Checks for:
        - Missing required fields
        - Null values
        - Empty required strings
        - Invalid numerical fields
        - Non-finite numerical values

    This tool validates structure and numerical types.
    It does not establish factual correctness.
    """

    print("-----------USING DATA VALIDATION TOOL-----------")

    if not records:
        return {"error": "No records were supplied."}

    if len(records) > MAX_DATASET_SIZE:
        return {"error": "Too many records."}

    errors = []
    valid_records = 0
    invalid_records = 0

    required = set(required_fields) | set(numeric_fields)

    for index, record in enumerate(records):
        record_errors = []

        # Check required fields
        for field in required:
            if field not in record:
                record_errors.append({
                    "field": field,
                    "error": "Missing field"
                })

            elif record[field] is None:
                record_errors.append({
                    "field": field,
                    "error": "Null value"
                })

            elif (
                isinstance(record[field], str)
                and not record[field].strip()
            ):
                record_errors.append({
                    "field": field,
                    "error": "Empty value"
                })

        # Check numerical fields
        for field in numeric_fields:
            if field in record and record[field] is not None:
                if not is_valid_number(record[field]):
                    record_errors.append({
                        "field": field,
                        "error": "Invalid numerical value"
                    })

        if record_errors:
            invalid_records += 1

            if len(errors) < 50:
                errors.append({
                    "record_index": index,
                    "errors": record_errors
                })

        else:
            valid_records += 1

    return {
        "valid": invalid_records == 0,
        "total_records": len(records),
        "valid_records": valid_records,
        "invalid_records": invalid_records,
        "errors": errors,
        "errors_truncated": invalid_records > len(errors)
    }


# =====================================================
# MCP Server
# =====================================================

def main():
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8002
    )


if __name__ == "__main__":
    main()