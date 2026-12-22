"""Experiment 2: ask a multimodal model whether a mask can skip human review.

Arms:
- L1 sees the picture only.
- L2 sees the picture plus the stability score and four shape numbers.

Neither arm is given the dataset name, the file name, the Dice, or how the box
was made; this script never opens truth.jsonl. Images leave this machine, so it
is for public data only.

  trial    a few calibration cases, called directly, to measure the real price
  submit   everything not yet scored, through the Batches API (half price)
  collect  fetch finished batches into scores.jsonl
  cost     what has been spent so far

--effort sets how hard the model thinks. It is chosen on the calibration half
only (--split calibration), then the test half is run once at that level.

Every paid step checks the budget first: money already spent, plus batches
still running, plus a padded estimate of the new calls must stay under
--max-usd.
"""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODEL = "claude-opus-5-6"
EFFORTS = ("low", "medium", "high", "xhigh")
MAX_TOKENS = 8000
PROMPT_VERSION = "v1"
USD_PER_MTOK = {"input": 4.00, "output": 20.00}
BATCH_DISCOUNT = 0.5
PADDING = 1.25  # estimates are padded so that a run cannot creep past the budget
BATCH_BYTES = 60_000_000  # the API limit is 256 MB; smaller uploads survive a slow connection
ARMS = ("L1", "L2")
PROBLEMS = ["none", "box_cuts_off_target", "mask_misses_part", "mask_includes_background", "wrong_region", "unclear_target"]

SYSTEM = """You review pre-annotations in a medical image labelling tool.

A person drew a box around one target (a lesion) and a segmentation model outlined the target inside that box. \
You get one picture with two panels: the left panel is the original image, the right panel is the same view with \
the model's outline in green and the person's box in yellow. The box may be too large, too small or off-centre, \
and the target may extend beyond it. The outline should follow the whole target, not the part that fits in the box.

Decide how closely the outline would match an expert's outline of the whole target. Work from the left panel first: \
find where the target really ends, then compare the green outline with it.

Return:
- main_problem: the most important defect, or "none".
- score: an integer from 0 to 100, your estimate of the overlap (Dice coefficient × 100) between the green outline \
and the expert's outline. 80 or more means the outline can be used without a person checking it. Use the full range \
and avoid round numbers, because the scores are used to rank cases."""

SCHEMA = {
    "type": "object",
    "properties": {
        "main_problem": {"type": "string", "enum": PROBLEMS},
        "score": {"type": "integer", "description": "0 to 100"},
    },
    "required": ["main_problem", "score"],
    "additionalProperties": False,
}


def user_text(case: dict, arm: str) -> str:
    if arm == "L1":
        return "Review this pre-annotation."
    return (
        "Review this pre-annotation. The tool also measured the following, without knowing the right answer:\n"
        f"- stability: {case['stability']:.3f} (0 to 1; how little the outline moves when the model's cut-off is "
        "varied; low values often mean a poor outline, but good outlines of blurry targets score low too)\n"
        f"- separate pieces in the outline: {case['components']}\n"
        f"- share of the outlined area in the largest piece: {case['largest_share']:.3f}\n"
        f"- outlined area divided by box area: {case['area_ratio']:.3f}\n"
        f"- box sides the outline touches: {case['sides_touched']} of 4"
    )


def picture(root: Path, case: dict) -> bytes:
    return (root / "pictures" / f"{case['id']}.jpg").read_bytes()


def request_params(case: dict, arm: str, jpeg: bytes, effort: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(jpeg).decode("ascii")}},
            {"type": "text", "text": user_text(case, arm)},
        ]}],
    }


def usd(usage: dict, batch: bool) -> float:
    cost = (usage["input_tokens"] * USD_PER_MTOK["input"] + usage["output_tokens"] * USD_PER_MTOK["output"]) / 1e6
    return cost * (BATCH_DISCOUNT if batch else 1.0)


def parse_message(message) -> dict:
    """A reply that cannot be trusted has score None and later counts as 'send to a person'."""
    usage = {"input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens}
    row = {"score": None, "main_problem": None, "stop_reason": message.stop_reason, "model": message.model, "usage": usage}
    if message.stop_reason != "end_turn":
        return row
    text = next((b.text for b in reversed(message.content) if b.type == "text"), "")
    try:
        data = json.loads(text)
        score = data["score"]
        problem = data["main_problem"]
    except (json.JSONDecodeError, KeyError, TypeError):
        row["stop_reason"] = "unparseable"
        return row
    if isinstance(score, bool) or not isinstance(score, int) or not 0 <= score <= 100 or problem not in PROBLEMS:
        row["stop_reason"] = "invalid_value"
        return row
    return {**row, "score": score, "main_problem": problem}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def mean_usd(scores: list[dict], arm: str, effort: str) -> float | None:
    """Mean full-price cost of one call in this arm at this effort, from calls already made."""
    prices = [usd(row["usage"], batch=False) for row in scores
              if (row["arm"], row["effort"]) == (arm, effort) and row.get("usage")]
    return float(np.mean(prices)) if prices else None


def spent(root: Path) -> tuple[float, float]:
    """(money already spent, money reserved for batches not collected yet)."""
    done = sum(row["usd"] for row in read_jsonl(root / "scores.jsonl"))
    collected = {row["batch_id"] for row in read_jsonl(root / "collected.jsonl")}
    reserved = sum(b["estimate_usd"] for b in read_jsonl(root / "batches.jsonl") if b["batch_id"] not in collected)
    return done, reserved


def check_budget(root: Path, estimate: float, max_usd: float) -> None:
    done, reserved = spent(root)
    total = done + reserved + estimate
    print(f"spent ${done:.2f} + running ${reserved:.2f} + this step up to ${estimate:.2f} = ${total:.2f} (limit ${max_usd:.2f})")
    if total > max_usd:
        raise SystemExit("over the budget; nothing was sent")


def chunks(items: list, size_of, limit: int) -> list[list]:
    """Split in order so that no chunk is larger than limit (a single oversized item gets its own)."""
    out, total = [], 0
    for item in items:
        size = size_of(item)
        if not out or total + size > limit:
            out.append([])
            total = 0
        out[-1].append(item)
        total += size
    return out


def pending(root: Path, cases: list[dict], arms: list[str], effort: str) -> list[tuple[dict, str]]:
    """Case x arm pairs with no reply yet at this effort and not inside a running batch."""
    taken = {(row["id"], row["arm"]) for row in read_jsonl(root / "scores.jsonl") if row["effort"] == effort}
    collected = {row["batch_id"] for row in read_jsonl(root / "collected.jsonl")}
    for batch in read_jsonl(root / "batches.jsonl"):
        if batch["batch_id"] not in collected and batch["effort"] == effort:
            taken |= {tuple(item) for item in batch["items"]}
    return [(case, arm) for case in cases for arm in arms if (case["id"], arm) not in taken]


def stamp(case_id: str, arm: str, effort: str, parsed: dict, batch: bool) -> dict:
    return {"id": case_id, "arm": arm, "prompt_version": PROMPT_VERSION, "effort": effort, **parsed,
            "usd": usd(parsed["usage"], batch) if parsed.get("usage") else 0.0,
            "batch": batch, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def trial(client, root: Path, n: int, effort: str, max_usd: float) -> None:
    cases = [c for c in read_jsonl(root / "cases.jsonl") if c["split"] == "calibration"][:n]
    todo = pending(root, cases, list(ARMS), effort)
    # No measurement yet: reserve for the worst case, every call using all of max_tokens.
    check_budget(root, len(todo) * (3000 * USD_PER_MTOK["input"] + MAX_TOKENS * USD_PER_MTOK["output"]) / 1e6, max_usd)

    def call(item):
        case, arm = item
        reply = client.messages.create(**request_params(case, arm, picture(root, case), effort))
        return stamp(case["id"], arm, effort, parse_message(reply), batch=False)

    errors = []
    with ThreadPoolExecutor(4) as pool:
        for future in as_completed([pool.submit(call, item) for item in todo]):
            try:
                append_jsonl(root / "scores.jsonl", [future.result()])  # save each paid reply as it arrives
            except Exception as error:  # one failed call must not discard the others
                errors.append(error)
    if errors:
        print(f"{len(errors)} calls failed, first: {type(errors[0]).__name__}: {errors[0]}")
    report_cost(root)


def submit(client, root: Path, split: str, effort: str, max_usd: float) -> None:
    cases = [c for c in read_jsonl(root / "cases.jsonl") if c["split"] == split]
    todo = pending(root, cases, list(ARMS), effort)
    if not todo:
        print("nothing left to submit")
        return
    scores = read_jsonl(root / "scores.jsonl")
    means = {arm: mean_usd(scores, arm, effort) for arm in ARMS}
    if None in means.values():
        raise SystemExit("run the trial at this effort first; there is no measured price yet")
    estimate = sum(means[arm] for _, arm in todo) * BATCH_DISCOUNT * PADDING
    check_budget(root, estimate, max_usd)
    for chunk in chunks(todo, lambda item: len(picture(root, item[0])) * 4 // 3 + 5000, BATCH_BYTES):
        batch = client.messages.batches.create(requests=[
            {"custom_id": f"{case['id']}-{arm}", "params": request_params(case, arm, picture(root, case), effort)}
            for case, arm in chunk
        ])
        append_jsonl(root / "batches.jsonl", [{
            "batch_id": batch.id, "effort": effort, "estimate_usd": sum(means[arm] for _, arm in chunk) * BATCH_DISCOUNT * PADDING,
            "items": [[case["id"], arm] for case, arm in chunk]}])
        print(f"submitted {len(chunk)} calls as {batch.id}", flush=True)


def collect(client, root: Path) -> None:
    collected = {row["batch_id"] for row in read_jsonl(root / "collected.jsonl")}
    for entry in read_jsonl(root / "batches.jsonl"):
        if entry["batch_id"] in collected:
            continue
        batch = client.messages.batches.retrieve(entry["batch_id"])
        if batch.processing_status != "ended":
            print(f"{batch.id}: {batch.processing_status}, {batch.request_counts.processing} still running")
            continue
        rows, failed = [], 0
        for item in client.messages.batches.results(batch.id):
            case_id, arm = item.custom_id.rsplit("-", 1)
            if item.result.type == "succeeded":
                rows.append(stamp(case_id, arm, entry["effort"], parse_message(item.result.message), batch=True))
            else:
                failed += 1  # errored / expired calls are not billed and stay pending
        append_jsonl(root / "scores.jsonl", rows)
        append_jsonl(root / "collected.jsonl", [{"batch_id": batch.id}])
        print(f"{batch.id}: {len(rows)} replies, {failed} failed (submit again to retry)")
    report_cost(root)


def report_cost(root: Path) -> None:
    scores = read_jsonl(root / "scores.jsonl")
    cases = read_jsonl(root / "cases.jsonl")
    for effort in EFFORTS:
        for arm in ARMS:
            rows = [r for r in scores if (r["arm"], r["effort"]) == (arm, effort)]
            if not rows:
                continue
            inputs, outputs = (np.mean([r["usage"][k] for r in rows]) for k in ("input_tokens", "output_tokens"))
            unusable = sum(r["score"] is None for r in rows)
            price = mean_usd(scores, arm, effort)
            left = len(pending(root, cases, [arm], effort))
            print(f"{effort} {arm}: {len(rows)} replies, mean {inputs:.0f} in / {outputs:.0f} out tokens, "
                  f"${price:.4f} each at full price, {unusable} unusable; "
                  f"{left} cases left, about ${left * price * BATCH_DISCOUNT:.2f} as a batch")
    print("spent ${:.2f}, running ${:.2f}".format(*spent(root)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["trial", "submit", "collect", "cost"])
    parser.add_argument("--root", type=Path, default=Path("platform/data/benchmarks/llm_judge"))
    parser.add_argument("--n", type=int, default=20, help="trial cases (each is sent to both arms)")
    parser.add_argument("--effort", choices=EFFORTS, default="medium")
    parser.add_argument("--split", choices=["calibration", "test"], default="calibration", help="which half to submit")
    parser.add_argument("--max-usd", type=float, default=30.0)
    args = parser.parse_args()
    if args.step == "cost":
        report_cost(args.root)
        return
    import anthropic

    client = anthropic.Anthropic()
    if args.step == "trial":
        trial(client, args.root, args.n, args.effort, args.max_usd)
    elif args.step == "submit":
        submit(client, args.root, args.split, args.effort, args.max_usd)
    else:
        collect(client, args.root)


if __name__ == "__main__":
    main()
