"""Dataset preprocessing for DEGLC++ benchmarks.

Four benchmarks:
1. MultiAgentBench: Collaborative multi-agent tasks
2. LiveCodeBench: Coding tasks with executable verification
3. MATH-500: Mathematical reasoning with exact-match evaluation
4. GSM8K: Grade school math word problems with exact-match evaluation
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkSample:
    """A single evaluation sample."""
    id: str
    task: str
    reference: str
    metadata: dict
    benchmark: str


class BenchmarkLoader(ABC):
    """Base class for benchmark data loading."""

    @abstractmethod
    def load(self, split: str = "test", max_samples: Optional[int] = None) -> list[BenchmarkSample]:
        """Load benchmark samples."""
        ...

    @abstractmethod
    def evaluate(self, prediction: str, reference: str, metadata: dict) -> dict:
        """Evaluate a single prediction."""
        ...


# =============================================================================
# MultiAgentBench
# =============================================================================

class MultiAgentBenchLoader(BenchmarkLoader):
    """Loader for MultiAgentBench collaborative multi-agent tasks.

    MultiAgentBench provides tasks requiring coordination:
    - Joint planning
    - Resource allocation
    - Collaborative problem-solving

    We use the HuggingFace version or local files.
    """

    DATASET_NAME = "MultiAgentBench/MultiAgentBench"

    def __init__(self, data_dir: Optional[str] = None, cache_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/deglc_pp/multiagentbench")

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> list[BenchmarkSample]:
        """Load MultiAgentBench tasks."""
        samples = []

        # Try loading from local file first
        local_path = Path(self.data_dir) / "multiagentbench.jsonl" if self.data_dir else None
        if local_path and local_path.exists():
            samples = self._load_from_file(local_path, max_samples)
        else:
            # Try HuggingFace datasets
            try:
                from datasets import load_dataset
                ds = load_dataset(self.DATASET_NAME, split=split, cache_dir=self.cache_dir)
                for i, item in enumerate(ds):
                    if max_samples and i >= max_samples:
                        break
                    samples.append(BenchmarkSample(
                        id=f"mab_{i}",
                        task=item.get("task", item.get("input", "")),
                        reference=item.get("answer", item.get("output", "")),
                        metadata={"category": item.get("category", "general")},
                        benchmark="multiagentbench",
                    ))
            except Exception as e:
                logger.warning(f"Could not load MultiAgentBench from HF: {e}")
                samples = self._generate_placeholder_samples(max_samples or 50)

        logger.info(f"Loaded {len(samples)} MultiAgentBench samples")
        return samples

    def _load_from_file(self, path: Path, max_samples: Optional[int]) -> list[BenchmarkSample]:
        samples = []
        with open(path) as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                item = json.loads(line)
                samples.append(BenchmarkSample(
                    id=f"mab_{i}",
                    task=item["task"],
                    reference=item["answer"],
                    metadata=item.get("metadata", {}),
                    benchmark="multiagentbench",
                ))
        return samples

    def _generate_placeholder_samples(self, n: int) -> list[BenchmarkSample]:
        """Generate placeholder samples for smoke testing."""
        tasks = [
            ("Plan a team strategy for building a web application with frontend, backend, and database components.",
             "A comprehensive plan with task assignment, timeline, and architecture decisions."),
            ("Coordinate resource allocation for three projects with shared constraints.",
             "An optimal allocation plan that satisfies all constraints."),
            ("Solve a collaborative debugging task where each agent sees different log files.",
             "The root cause is identified and a fix is proposed."),
        ]
        samples = []
        for i in range(n):
            task, answer = tasks[i % len(tasks)]
            samples.append(BenchmarkSample(
                id=f"mab_{i}",
                task=f"{task} (Variant {i})",
                reference=answer,
                metadata={"category": "collaborative", "placeholder": True},
                benchmark="multiagentbench",
            ))
        return samples

    def evaluate(self, prediction: str, reference: str, metadata: dict) -> dict:
        """Evaluate collaborative task completion.

        For BBH-sourced tasks: exact-match after normalization.
        Falls back to token-overlap F1 for free-form tasks.
        """
        source = metadata.get("source", "")

        if source == "bigbench_hard":
            # BBH tasks have short deterministic answers — use exact match
            pred_answer = self._extract_bbh_answer(prediction)
            ref_norm = reference.strip().strip("()").lower()
            pred_norm = pred_answer.strip().strip("()").lower()
            exact_match = float(pred_norm == ref_norm)
            return {"success": exact_match, "f1": exact_match, "predicted": pred_answer, "reference": reference}

        # Original F1 logic for free-form tasks
        pred_tokens = set(prediction.lower().split())
        ref_tokens = set(reference.lower().split())

        if not pred_tokens or not ref_tokens:
            return {"success": 0.0, "f1": 0.0}

        overlap = pred_tokens & ref_tokens
        precision = len(overlap) / len(pred_tokens)
        recall = len(overlap) / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        success = float(f1 > 0.3)
        return {"success": success, "f1": f1}

    @staticmethod
    def _extract_bbh_answer(text: str) -> str:
        """Extract answer from model output for BBH tasks.

        Handles patterns like:
        - 'The answer is (X)' / 'the answer is X'
        - '\\boxed{X}'
        - Last parenthesized option like '(A)' or '(B)'
        - Last standalone word/number
        """
        import re

        # Try "the answer is (X)" or "the answer is X"
        m = re.findall(r"(?:answer|result)\s*(?:is|:)\s*\(?\s*([A-Za-z0-9][^\.\n,]*?)\s*\)?(?:\.|,|\n|$)", text, re.IGNORECASE)
        if m:
            return m[-1].strip().strip("()")

        # Try \boxed{}
        boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
        if boxed:
            return boxed[-1].strip()

        # Try last parenthesized single letter/word like (A), (B), (Yes), (No)
        paren = re.findall(r"\(([A-Za-z][A-Za-z0-9 ]*?)\)", text)
        if paren:
            return paren[-1].strip()

        # Fall back to last line's content
        lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
        if lines:
            return lines[-1].strip()

        return text.strip()


# =============================================================================
# LiveCodeBench
# =============================================================================

class LiveCodeBenchLoader(BenchmarkLoader):
    """Loader for LiveCodeBench coding tasks.

    LiveCodeBench provides coding problems with test cases.
    We evaluate pass@1 via actual execution.
    """

    DATASET_NAME = "livecodebench/execution-v2"

    def __init__(self, data_dir: Optional[str] = None, cache_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/deglc_pp/livecodebench")

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> list[BenchmarkSample]:
        """Load LiveCodeBench tasks."""
        samples = []

        local_path = Path(self.data_dir) / "livecodebench.jsonl" if self.data_dir else None
        if local_path and local_path.exists():
            samples = self._load_from_file(local_path, max_samples)
        else:
            try:
                from datasets import load_dataset
                ds = load_dataset(self.DATASET_NAME, split=split, cache_dir=self.cache_dir)
                for i, item in enumerate(ds):
                    if max_samples and i >= max_samples:
                        break

                    task = item.get("question") or item.get("prompt")
                    if not task:
                        function_name = item.get("function_name", "solve")
                        sample_input = item.get("input", "")
                        sample_output = item.get("output", "")
                        task = (
                            f"Write a Python function `{function_name}` that matches the expected behavior. "
                            f"Example: {sample_input} -> {sample_output}"
                        )

                    reference = item.get("solution") or item.get("canonical_solution") or item.get("code", "")

                    test_cases = item.get("test") or item.get("test_cases")
                    if not test_cases:
                        sample_input = item.get("input", "")
                        sample_output = item.get("output", "")
                        if sample_input and sample_output:
                            test_cases = f"assert str({sample_input}) == str({sample_output})"
                        else:
                            test_cases = ""

                    samples.append(BenchmarkSample(
                        id=f"lcb_{i}",
                        task=task,
                        reference=reference,
                        metadata={
                            "test_cases": test_cases,
                            "difficulty": item.get("difficulty", "medium"),
                            "function_name": item.get("function_name", ""),
                            "placeholder": False,
                            "language": "python",
                        },
                        benchmark="livecodebench",
                    ))
            except Exception as e:
                logger.warning(f"Could not load LiveCodeBench from HF: {e}")
                samples = self._generate_placeholder_samples(max_samples or 50)

        logger.info(f"Loaded {len(samples)} LiveCodeBench samples")
        return samples

    def _load_from_file(self, path: Path, max_samples: Optional[int]) -> list[BenchmarkSample]:
        samples = []
        with open(path) as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                item = json.loads(line)
                samples.append(BenchmarkSample(
                    id=f"lcb_{i}",
                    task=item["task"],
                    reference=item["solution"],
                    metadata=item.get("metadata", {}),
                    benchmark="livecodebench",
                ))
        return samples

    def _generate_placeholder_samples(self, n: int) -> list[BenchmarkSample]:
        """Generate placeholder coding tasks for smoke testing."""
        tasks = [
            {
                "task": "Write a Python function `two_sum(nums, target)` that returns indices of two numbers that add up to target.",
                "solution": "def two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n    return []",
                "test_cases": "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]",
            },
            {
                "task": "Write a Python function `is_palindrome(s)` that checks if a string is a palindrome, ignoring non-alphanumeric characters.",
                "solution": "def is_palindrome(s):\n    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]",
                "test_cases": "assert is_palindrome('A man, a plan, a canal: Panama') == True\nassert is_palindrome('race a car') == False",
            },
            {
                "task": "Write a Python function `max_subarray(nums)` that finds the contiguous subarray with the largest sum.",
                "solution": "def max_subarray(nums):\n    max_sum = curr = nums[0]\n    for n in nums[1:]:\n        curr = max(n, curr + n)\n        max_sum = max(max_sum, curr)\n    return max_sum",
                "test_cases": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([1]) == 1",
            },
        ]
        samples = []
        for i in range(n):
            t = tasks[i % len(tasks)]
            samples.append(BenchmarkSample(
                id=f"lcb_{i}",
                task=f"{t['task']} (Variant {i})",
                reference=t["solution"],
                metadata={
                    "test_cases": t["test_cases"],
                    "difficulty": "medium",
                    "placeholder": True,
                    "language": "python",
                },
                benchmark="livecodebench",
            ))
        return samples

    def evaluate(self, prediction: str, reference: str, metadata: dict) -> dict:
        """Evaluate code by execution with test cases.

        Returns pass@1 based on whether all test cases pass.
        """
        test_cases = metadata.get("test_cases", "")
        if not test_cases:
            return {"pass_at_1": 0.0, "error": "no_tests"}

        # Extract code from prediction (handle markdown code blocks)
        code = self._extract_code(prediction)
        if not code:
            code = prediction

        # Try to execute
        full_code = f"{code}\n\n{test_cases}"
        try:
            result = subprocess.run(
                ["python", "-c", full_code],
                capture_output=True,
                text=True,
                timeout=10,
            )
            passed = result.returncode == 0
            return {
                "pass_at_1": float(passed),
                "error": result.stderr if not passed else None,
            }
        except subprocess.TimeoutExpired:
            return {"pass_at_1": 0.0, "error": "timeout"}
        except Exception as e:
            return {"pass_at_1": 0.0, "error": str(e)}

    @staticmethod
    def _extract_code(text: str) -> str:
        """Extract Python code from markdown code blocks."""
        pattern = r"```(?:python)?\s*\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()
        return text.strip()


# =============================================================================
# MATH-500
# =============================================================================

class MATH500Loader(BenchmarkLoader):
    """Loader for MATH-500 mathematical reasoning benchmark.

    MATH-500 is a curated subset of MATH with exact-match evaluation.
    """

    DATASET_NAME = "HuggingFaceH4/MATH-500"

    def __init__(self, data_dir: Optional[str] = None, cache_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/deglc_pp/math500")

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> list[BenchmarkSample]:
        """Load MATH-500 problems."""
        samples = []

        local_path = Path(self.data_dir) / "math500.jsonl" if self.data_dir else None
        if local_path and local_path.exists():
            samples = self._load_from_file(local_path, max_samples)
        else:
            try:
                from datasets import load_dataset
                ds = load_dataset(self.DATASET_NAME, split=split, cache_dir=self.cache_dir)
                for i, item in enumerate(ds):
                    if max_samples and i >= max_samples:
                        break
                    samples.append(BenchmarkSample(
                        id=f"math_{i}",
                        task=item.get("problem", ""),
                        reference=item.get("answer", ""),
                        metadata={
                            "level": item.get("level", ""),
                            "type": item.get("type", ""),
                            "solution": item.get("solution", ""),
                        },
                        benchmark="math500",
                    ))
            except Exception as e:
                logger.warning(f"Could not load MATH-500 from HF: {e}")
                samples = self._generate_placeholder_samples(max_samples or 50)

        logger.info(f"Loaded {len(samples)} MATH-500 samples")
        return samples

    def _load_from_file(self, path: Path, max_samples: Optional[int]) -> list[BenchmarkSample]:
        samples = []
        with open(path) as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                item = json.loads(line)
                samples.append(BenchmarkSample(
                    id=f"math_{i}",
                    task=item["problem"],
                    reference=item["answer"],
                    metadata=item.get("metadata", {}),
                    benchmark="math500",
                ))
        return samples

    def _generate_placeholder_samples(self, n: int) -> list[BenchmarkSample]:
        """Generate placeholder math problems for smoke testing."""
        tasks = [
            ("Find the value of $2^{10}$.", "1024"),
            ("What is the sum of the first 100 positive integers?", "5050"),
            ("If $f(x) = x^2 + 3x + 2$, find $f(5)$.", "42"),
            ("What is 17 * 23?", "391"),
            ("Find the GCD of 48 and 36.", "12"),
        ]
        samples = []
        for i in range(n):
            task, answer = tasks[i % len(tasks)]
            samples.append(BenchmarkSample(
                id=f"math_{i}",
                task=task,
                reference=answer,
                metadata={"level": "Level 1", "type": "Algebra", "placeholder": True},
                benchmark="math500",
            ))
        return samples

    def evaluate(self, prediction: str, reference: str, metadata: dict) -> dict:
        """Evaluate with exact match after normalization.

        Extracts the final boxed answer and compares.
        """
        pred_answer = self._extract_answer(prediction)
        ref_answer = self._normalize(reference)
        pred_normalized = self._normalize(pred_answer)

        exact_match = float(pred_normalized == ref_answer)

        return {"exact_match": exact_match, "predicted": pred_answer, "reference": ref_answer}

    @staticmethod
    def _extract_answer(text: str) -> str:
        """Extract answer from \\boxed{} or last numerical value."""
        # Try \\boxed{} with proper nested brace handling
        boxed_matches = []
        idx = 0
        while True:
            start = text.find("\\boxed{", idx)
            if start == -1:
                break
            # Find matching closing brace
            depth = 0
            i = start + len("\\boxed{")
            while i < len(text):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    if depth == 0:
                        boxed_matches.append(text[start + len("\\boxed{"):i])
                        break
                    depth -= 1
                i += 1
            idx = i + 1 if i < len(text) else len(text)
        if boxed_matches:
            return boxed_matches[-1]

        # Try "The answer is X" pattern
        answer_pattern = re.findall(r"(?:answer|result)\s*(?:is|=)\s*([^\.\n]+)", text, re.IGNORECASE)
        if answer_pattern:
            return answer_pattern[-1].strip().rstrip('.')

        # Fall back to last number
        numbers = re.findall(r"-?\d+\.?\d*", text)
        if numbers:
            return numbers[-1]

        return text.strip()

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize answer for comparison."""
        text = text.strip().lower()
        text = text.replace("$", "").replace("\\", "").replace(" ", "")
        # Remove trailing zeros after decimal
        try:
            val = float(text)
            if val == int(val):
                text = str(int(val))
            else:
                text = str(val)
        except ValueError:
            pass
        return text


# =============================================================================
# GSM8K: Grade School Math 8K
# =============================================================================

class GSM8KLoader(BenchmarkLoader):
    """Loader for GSM8K grade-school math benchmark.

    GSM8K (Cobbe et al., 2021) contains 8.5K linguistically diverse
    grade-school math word problems requiring 2-8 step reasoning.
    Test split has 1319 samples.  Answers are extracted from the
    ``#### <number>`` annotation at the end of each solution.
    """

    DATASET_NAME = "openai/gsm8k"

    def __init__(self, data_dir: Optional[str] = None, cache_dir: Optional[str] = None):
        self.data_dir = data_dir
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/deglc_pp/gsm8k")

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> list[BenchmarkSample]:
        """Load GSM8K problems."""
        samples = []

        local_path = Path(self.data_dir) / "gsm8k.jsonl" if self.data_dir else None
        if local_path and local_path.exists():
            samples = self._load_from_file(local_path, max_samples)
        else:
            try:
                from datasets import load_dataset
                ds = load_dataset(self.DATASET_NAME, "main", split=split, cache_dir=self.cache_dir)
                for i, item in enumerate(ds):
                    if max_samples and i >= max_samples:
                        break
                    answer_text = item.get("answer", "")
                    numeric_answer = self._extract_hash_answer(answer_text)
                    samples.append(BenchmarkSample(
                        id=f"gsm_{i}",
                        task=item.get("question", ""),
                        reference=numeric_answer,
                        metadata={
                            "full_solution": answer_text,
                        },
                        benchmark="gsm8k",
                    ))
            except Exception as e:
                logger.warning(f"Could not load GSM8K from HF: {e}")
                samples = self._generate_placeholder_samples(max_samples or 50)

        logger.info(f"Loaded {len(samples)} GSM8K samples")
        return samples

    def _load_from_file(self, path: Path, max_samples: Optional[int]) -> list[BenchmarkSample]:
        samples = []
        with open(path) as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                item = json.loads(line)
                samples.append(BenchmarkSample(
                    id=f"gsm_{i}",
                    task=item["question"],
                    reference=item["answer"],
                    metadata=item.get("metadata", {}),
                    benchmark="gsm8k",
                ))
        return samples

    @staticmethod
    def _extract_hash_answer(text: str) -> str:
        """Extract the numeric answer after #### in GSM8K format."""
        match = re.search(r"####\s*(.+)$", text, re.MULTILINE)
        if match:
            return match.group(1).strip().replace(",", "")
        # Fallback: last number in text
        numbers = re.findall(r"-?[\d,]+\.?\d*", text)
        if numbers:
            return numbers[-1].replace(",", "")
        return text.strip()

    def _generate_placeholder_samples(self, n: int) -> list[BenchmarkSample]:
        """Generate placeholder GSM8K-style problems for smoke testing."""
        tasks = [
            ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?", "72"),
            ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?", "10"),
            ("Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?", "5"),
        ]
        samples = []
        for i in range(n):
            task, answer = tasks[i % len(tasks)]
            samples.append(BenchmarkSample(
                id=f"gsm_{i}",
                task=task,
                reference=answer,
                metadata={"placeholder": True},
                benchmark="gsm8k",
            ))
        return samples

    def evaluate(self, prediction: str, reference: str, metadata: dict) -> dict:
        """Evaluate with exact match after numeric normalization."""
        pred_answer = self._extract_predicted_answer(prediction)
        ref_answer = self._normalize_number(reference)
        pred_normalized = self._normalize_number(pred_answer)
        exact_match = float(pred_normalized == ref_answer)
        return {"exact_match": exact_match, "predicted": pred_answer, "reference": ref_answer}

    def _extract_predicted_answer(self, text: str) -> str:
        """Extract the numeric answer from model output."""
        # Try #### format first (if model mimics GSM8K format)
        hash_match = re.search(r"####\s*(.+?)(?:\n|$)", text)
        if hash_match:
            return hash_match.group(1).strip().replace(",", "")
        # Try \\boxed{}
        boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
        if boxed:
            return boxed[-1].replace(",", "")
        # Try "the answer is X"
        answer_pattern = re.findall(
            r"(?:answer|result|total)\s*(?:is|=|:)\s*\$?\s*([^\.\n,]+)",
            text, re.IGNORECASE,
        )
        if answer_pattern:
            candidate = answer_pattern[-1].strip().rstrip(".")
            nums = re.findall(r"-?[\d,]+\.?\d*", candidate)
            if nums:
                return nums[0].replace(",", "")
        # Fallback: last number
        numbers = re.findall(r"-?[\d,]+\.?\d*", text)
        if numbers:
            return numbers[-1].replace(",", "")
        return text.strip()

    @staticmethod
    def _normalize_number(text: str) -> str:
        """Normalize a numeric string for comparison."""
        text = text.strip().replace(",", "").replace("$", "").replace(" ", "")
        try:
            val = float(text)
            if val == int(val):
                return str(int(val))
            return str(val)
        except ValueError:
            return text.lower()


# =============================================================================
# Benchmark Registry
# =============================================================================

BENCHMARK_REGISTRY = {
    "multiagentbench": MultiAgentBenchLoader,
    "livecodebench": LiveCodeBenchLoader,
    "math500": MATH500Loader,
    "gsm8k": GSM8KLoader,
}


def load_benchmark(
    name: str,
    split: str = "test",
    max_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    **kwargs,
) -> tuple[BenchmarkLoader, list[BenchmarkSample]]:
    """Load a benchmark by name.

    Returns: (loader, samples) tuple
    """
    if name not in BENCHMARK_REGISTRY:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(BENCHMARK_REGISTRY.keys())}")

    loader = BENCHMARK_REGISTRY[name](data_dir=data_dir, **kwargs)
    samples = loader.load(split=split, max_samples=max_samples)
    return loader, samples
