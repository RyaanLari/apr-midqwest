"""Model-independent reference for the frozen SPEC-002 next-token protocol.

Model adapters supply unshifted logits and honor each row's block-causal
attention and segment-local positions. This module is a CPU oracle for small
corpora and adapter checks. It retains token identities for coverage auditing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence


TargetKey = tuple[str, int]
SPLITS = ("train", "validation", "test")


def _digest(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SourceDocument:
    document_id: str
    source_group: str
    split: str
    text: str


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    source_group: str
    split: str
    text_sha256: str


@dataclass(frozen=True)
class CorpusAudit:
    corpus_id: str
    revision: str
    source_records_sha256: str
    eligible: tuple[DocumentRecord, ...]
    duplicate_to_retained: tuple[tuple[str, str], ...]
    empty_documents: tuple[str, ...]

    def manifest(self) -> dict:
        payload = asdict(self)
        return {**payload, "manifest_sha256": _digest(payload)}


def canonical_text(text: str) -> str:
    """The exact text normalized before hashing and external tokenization."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def assign_split(source_group: str, salt: str, *, train_bps: int, validation_bps: int) -> str:
    """Assign a stable source group using registered integer split boundaries."""
    if not source_group or not salt:
        raise ValueError("A stable source group and registered split salt are required.")
    if (type(train_bps) is not int or type(validation_bps) is not int
            or not 0 <= train_bps <= 10_000 or not 0 <= validation_bps <= 10_000 - train_bps):
        raise ValueError("Split weights must be nonnegative basis points totaling at most 10000.")
    bucket = (int(_digest((salt, source_group)), 16) * 10_000) // (1 << 256)
    if bucket < train_bps:
        return "train"
    if bucket < train_bps + validation_bps:
        return "validation"
    return "test"


def audit_corpus(corpus_id: str, revision: str, documents: Iterable[SourceDocument]) -> CorpusAudit:
    """Audit named source splits jointly before selecting an evaluation split."""
    if not corpus_id or not revision:
        raise ValueError("Corpus identity and revision are required.")
    split_by_group: dict[str, str] = {}
    retained_by_hash: dict[str, DocumentRecord] = {}
    seen_ids: set[str] = set()
    source_records, eligible, duplicates, empty = [], [], [], []
    for document in sorted(documents, key=lambda item: item.document_id):
        doc_id = document.document_id
        if not doc_id or doc_id in seen_ids:
            raise ValueError(f"Missing or duplicate document ID: {doc_id!r}")
        seen_ids.add(doc_id)
        if not document.source_group or document.split not in SPLITS:
            raise ValueError(f"Missing source group or invalid split for {doc_id!r}")
        if split_by_group.setdefault(document.source_group, document.split) != document.split:
            raise ValueError(f"Source group crosses splits: {document.source_group!r}")
        text = canonical_text(document.text)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        record = DocumentRecord(doc_id, document.source_group, document.split, digest)
        source_records.append(asdict(record))
        if not text.strip():
            empty.append(doc_id)
            continue
        previous = retained_by_hash.get(digest)
        if previous is not None:
            if previous.split != document.split:
                raise ValueError(f"Exact duplicate crosses splits: {previous.document_id!r}, {doc_id!r}")
            duplicates.append((doc_id, previous.document_id))
            continue
        eligible.append(record)
        retained_by_hash[digest] = record
    return CorpusAudit(corpus_id, revision, _digest(source_records), tuple(eligible), tuple(duplicates), tuple(empty))


@dataclass(frozen=True)
class TokenizerIdentity:
    tokenizer_id: str
    revision: str
    vocabulary_size: int
    files_sha256: tuple[tuple[str, str], ...]
    bos_id: int | None = None
    eos_id: int | None = None
    pad_id: int | None = None

    def __post_init__(self) -> None:
        if not self.tokenizer_id or not self.revision:
            raise ValueError("Tokenizer identity and revision are required.")
        if type(self.vocabulary_size) is not int or self.vocabulary_size < 1:
            raise ValueError("Vocabulary size must be a positive integer.")
        files = dict(self.files_sha256)
        if not files or len(files) != len(self.files_sha256) or any(
            not name or re.fullmatch("[a-f0-9]{64}", digest) is None for name, digest in files.items()
        ):
            raise ValueError("Provide unique tokenizer file names with lowercase SHA-256 values.")
        for token in (self.bos_id, self.eos_id, self.pad_id):
            if token is not None:
                _check_token(token, self.vocabulary_size)

    def manifest(self) -> dict:
        return {**asdict(self), "files_sha256": dict(self.files_sha256)}


def _check_token(token_id: int, vocabulary_size: int) -> None:
    if type(token_id) is not int or not 0 <= token_id < vocabulary_size:
        raise ValueError(f"Token ID outside vocabulary: {token_id!r}")


@dataclass(frozen=True)
class PackedRow:
    input_ids: tuple[int, ...]
    segment_ids: tuple[int | None, ...]
    position_ids: tuple[int, ...]
    target_keys: tuple[TargetKey | None, ...]

    def __post_init__(self) -> None:
        width = len(self.input_ids)
        if width < 2 or any(
            len(values) != width for values in (self.segment_ids, self.position_ids, self.target_keys)
        ):
            raise ValueError("Packed row fields must share a width of at least two.")
        last_segment = -1
        last_position = -1
        padding_started = False
        for segment, position, key in zip(self.segment_ids, self.position_ids, self.target_keys):
            if segment is None:
                if position != 0 or key is not None:
                    raise ValueError("Padding cannot carry a target or nonzero position.")
                padding_started = True
                continue
            if padding_started:
                raise ValueError("Packed rows use right padding only.")
            if segment == last_segment and last_segment >= 0:
                if position != last_position + 1:
                    raise ValueError("Positions must be contiguous within a segment.")
            elif segment != last_segment + 1 or position != 0 or key is not None:
                raise ValueError("Each new segment starts at local position zero without a target.")
            last_segment, last_position = segment, position

    def prediction_indices(self) -> tuple[tuple[int, int], ...]:
        """Return (predictor logit index, target token index) after the sole shift."""
        return tuple((target - 1, target) for target, key in enumerate(self.target_keys) if key is not None)

    def attention_allowed(self) -> tuple[tuple[bool, ...], ...]:
        """True means key column is visible to query row. Padding sees nothing."""
        return tuple(
            tuple(segment is not None and segment == key_segment and key <= query
                  for key, key_segment in enumerate(self.segment_ids))
            for query, segment in enumerate(self.segment_ids)
        )


@dataclass(frozen=True)
class EvaluationPlan:
    rows: tuple[PackedRow, ...]
    expected_targets: tuple[TargetKey, ...]
    manifest: dict


def _windows(tokens: tuple[int, ...], context: int, stride: int) -> Iterable[tuple[int, int, int]]:
    """Yield (start, end, first_owned_target), in absolute document offsets."""
    first_target = 1
    end = min(context, len(tokens))
    while first_target < end:
        yield max(0, end - context), end, first_target
        first_target = end
        end = min(end + stride, len(tokens))


def make_plan(
    corpus: CorpusAudit,
    split: str,
    tokenizer: TokenizerIdentity,
    document_tokens: Mapping[str, Sequence[int]],
    *,
    context_tokens: int,
    stride: int,
    row_tokens: int | None = None,
    pack: bool = True,
    add_bos: bool = False,
    add_eos: bool = False,
) -> EvaluationPlan:
    """Token arrays come from canonical text, without automatic special tokens."""
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split!r}")
    if type(context_tokens) is not int or context_tokens < 2:
        raise ValueError("Context length must be an integer of at least two.")
    if type(stride) is not int or not 1 <= stride < context_tokens:
        raise ValueError("Stride must be between one and context length minus one.")
    width = context_tokens if row_tokens is None else row_tokens
    if type(width) is not int or width < context_tokens:
        raise ValueError("Packed row width must be at least the context length.")
    if any(type(flag) is not bool for flag in (pack, add_bos, add_eos)):
        raise ValueError("Packing and special-token switches must be booleans.")
    if tokenizer.pad_id is None or (add_bos and tokenizer.bos_id is None) or (add_eos and tokenizer.eos_id is None):
        raise ValueError("Tokenizer IDs are required for padding and any explicit BOS/EOS.")
    records = [record for record in corpus.eligible if record.split == split]
    if set(document_tokens) != {record.document_id for record in records}:
        raise ValueError("Tokenized documents must exactly match the audited eligible split.")

    rows: list[PackedRow] = []
    expected: list[TargetKey] = []
    token_records = []
    ids: list[int] = []
    segments: list[int | None] = []
    positions: list[int] = []
    keys: list[TargetKey | None] = []
    segment = 0

    def flush_row() -> None:
        padding = width - len(ids)
        rows.append(PackedRow(
            tuple(ids + [tokenizer.pad_id] * padding),
            tuple(segments + [None] * padding),
            tuple(positions + [0] * padding),
            tuple(keys + [None] * padding),
        ))
        ids.clear()
        segments.clear()
        positions.clear()
        keys.clear()

    for record in records:
        raw = tuple(document_tokens[record.document_id])
        for token in raw:
            _check_token(token, tokenizer.vocabulary_size)
        tokens = ((tokenizer.bos_id,) if add_bos else ()) + raw + ((tokenizer.eos_id,) if add_eos else ())
        doc_id = record.document_id
        token_records.append({"document_id": doc_id, "token_count": len(tokens), "token_ids_sha256": _digest(tokens)})
        expected.extend((doc_id, index) for index in range(1, len(tokens)))
        for start, end, first_target in _windows(tokens, context_tokens, stride):
            window_width = end - start
            if ids and (not pack or len(ids) + window_width > width):
                flush_row()
                segment = 0
            ids.extend(tokens[start:end])
            segments.extend([segment] * window_width)
            positions.extend(range(window_width))
            keys.extend((doc_id, index) if index >= first_target else None for index in range(start, end))
            segment += 1
    if ids:
        flush_row()

    manifest = {
        "protocol_id": "SPEC-002-v1", "corpus": corpus.manifest(), "split": split,
        "tokenizer": tokenizer.manifest(), "document_tokens": token_records,
        "context_tokens": context_tokens, "stride": stride, "row_tokens": width,
        "pack": pack, "add_bos": add_bos, "add_eos": add_eos, "row_count": len(rows),
        "expected_target_count": len(expected), "target_keys_sha256": _digest(expected),
    }
    return EvaluationPlan(tuple(rows), tuple(expected), {**manifest, "plan_sha256": _digest(manifest)})


@dataclass(frozen=True)
class TokenLoss:
    key: TargetKey
    nll: float


def score_row(row: PackedRow, logits: Sequence[Sequence[float]], vocabulary_size: int) -> tuple[TokenLoss, ...]:
    """Score raw model output at prefix positions using stable log-sum-exp."""
    if len(logits) != len(row.input_ids):
        raise ValueError("Unshifted logits must have exactly one row per input position.")
    losses = []
    for logit_index, target_index in row.prediction_indices():
        target = row.input_ids[target_index]
        _check_token(target, vocabulary_size)
        scores = logits[logit_index]
        if len(scores) != vocabulary_size or not all(math.isfinite(score) for score in scores):
            raise ValueError("Scored logits must be finite and match the declared vocabulary size.")
        maximum = max(scores)
        log_partition = math.log(math.fsum(math.exp(score - maximum) for score in scores))
        key = row.target_keys[target_index]
        if key is None:  # Defensive check for externally constructed rows.
            raise ValueError("A scored target must have a document identity.")
        losses.append(TokenLoss(key, (maximum - scores[target]) + log_partition))
    return tuple(losses)


@dataclass(frozen=True)
class NLLSummary:
    total_nll: float
    valid_tokens: int
    mean_nll: float
    perplexity: float


def summarize(batches: Iterable[Iterable[TokenLoss]], expected_targets: Iterable[TargetKey]) -> NLLSummary:
    """Audit exact-once target coverage across all rows and batches of a split."""
    remaining: set[TargetKey] = set()
    for key in expected_targets:
        if key in remaining:
            raise ValueError(f"Duplicate expected target: {key!r}")
        remaining.add(key)

    def nlls() -> Iterable[float]:
        for batch in batches:
            for loss in batch:
                if loss.key not in remaining:
                    raise ValueError(f"Duplicate or out-of-scope scored target: {loss.key!r}")
                if not math.isfinite(loss.nll) or loss.nll < 0:
                    raise ValueError("Token NLL must be finite and nonnegative.")
                remaining.remove(loss.key)
                yield loss.nll

    count = len(remaining)
    total = math.fsum(nlls())
    if remaining:
        raise ValueError(f"Missing scored targets: {len(remaining)}")
    if count == 0:
        raise ValueError("Perplexity is undefined for zero valid tokens.")
    mean = total / count
    return NLLSummary(total, count, mean, math.exp(mean))


def teacher_normalized_ppl(student: Mapping[str, float], teacher: Mapping[str, float]) -> float:
    """Paper-style macro mean of matched corpus-level student/teacher PPL ratios."""
    if not student or student.keys() != teacher.keys():
        raise ValueError("Provide the same nonempty corpus keys for student and teacher.")
    if any(not math.isfinite(value) or value < 1 for value in (*student.values(), *teacher.values())):
        raise ValueError("Corpus perplexities must be finite and at least one.")
    return math.fsum(student[key] / teacher[key] / len(student) for key in sorted(student))
