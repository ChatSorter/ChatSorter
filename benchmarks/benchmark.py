#!/usr/bin/env python3
"""
LoCoMo benchmark harness for ChatSorter.

It drives a running ChatSorter server over HTTP (/ingest, /search, /health).
That server is not part of this repository; see README.md in this folder.
It only needs Python 3.10+ and `requests`, and it never reads or prints
ChatSorter, Stripe or Firebase keys. API keys come from environment
variables:

    CHATSORTER_API_KEY   a PAID-plan ChatSorter key (a full run is far above
                         the demo limit)
    OPENAI_API_KEY       only for the openai / openai-batch backends

Stages (each can be re-run; results are appended to files in --out, so a
crash costs nothing):

    ingest     load the conversation into ChatSorter through /ingest and
               wait until it is fully processed
    retrieve   run /search for every question and save what came back
    answer     have a model answer each question from the retrieved memories
    judge      have a model grade each answer against the gold answer
    report     print scores and an integrity verdict (VALID / INVALID, with
               reasons)
    all        ingest, retrieve, answer, judge, report (local backends only)
    models     list the model IDs your OpenAI key can use, so you can pass
               the exact string

Defaults follow Mem0's published LoCoMo runner (mem0ai/memory-benchmarks):
their answer and judge prompts (copied verbatim), speaker A = user and
B = assistant, image captions in the text, 1,540 questions (categories 1-4),
and retrieval of 50 memories scored at 10, 20 and 50. Use --prompt-style own
for this script's simpler prompts. Answers and judgments are stored per
prompt style, so the two never overwrite each other.

Local test (any Ollama model), first conversation only. Ingest runs once;
later runs reuse it and only re-search, re-answer and re-judge what is
missing:

    python benchmark.py all --data locomo10.json --conv 0 --run-id gemma_r1 ^
        --chatsorter-url https://api.chatsorter.com --backend ollama ^
        --answer-model <ollama model> --judge-model <ollama model> --cutoffs 50

Paid run through the OpenAI Batch API (retrieval stays local, answers and
judging go to OpenAI):

    python benchmark.py ingest   ... --run-id full_r1 --all
    python benchmark.py retrieve ... --run-id full_r1 --all
    python benchmark.py answer   --backend openai-batch --answer-model <ID> ^
        --run-id full_r1 --all --yes
    python benchmark.py answer   --backend openai-batch --collect ^
        --run-id full_r1 --all
    python benchmark.py judge    --backend openai-batch --judge-model <ID> ^
        --run-id full_r1 --all --yes
    python benchmark.py judge    --backend openai-batch --collect ^
        --run-id full_r1 --all
    python benchmark.py report   --run-id full_r1 --all
"""

import argparse
import hashlib
import json
import os
import re
import string
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ImportError:
    print("pip install requests")
    sys.exit(1)

SCRIPT_VERSION = "2.0"

# LoCoMo question categories: 1 multi-hop, 2 temporal, 3 open-domain,
# 4 single-hop, 5 adversarial (unanswerable). The names are unverified;
# check the dataset README before quoting them.
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        1,
    )
}


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


_FILE_LOCK = threading.Lock()


def append_jsonl(path, row):
    with _FILE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def drop_llm_rows(out, prefix=None, ids=None):
    """Forget stored answers and judgments (every prompt style) for these
    questions so they are redone.

    prefix: drop every row whose id starts with it (e.g. "3_17@").
    ids: drop exactly these ids.
    """
    with _FILE_LOCK:
        for f in list(out.glob("answers_*.jsonl")) + list(
            out.glob("judgments_*.jsonl")
        ):
            rows = read_jsonl(f)
            keep = [
                r
                for r in rows
                if not (
                    (prefix and r["id"].startswith(prefix))
                    or (ids and r["id"] in ids)
                )
            ]
            if len(keep) != len(rows):
                f.write_text(
                    "".join(
                        json.dumps(r, ensure_ascii=False) + "\n" for r in keep
                    ),
                    encoding="utf-8",
                )


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def parse_session_date(text):
    """'1:56 pm on 8 May, 2023' -> '2023-05-08'. Returns None when it cannot be
    parsed."""
    if not text:
        return None
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", text)
    if not m:
        return None
    month = MONTHS.get(m.group(2).lower())
    if not month:
        return None
    return f"{int(m.group(3)):04d}-{month:02d}-{int(m.group(1)):02d}"


def load_conversations(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def caption_tag(turn):
    """Image tag, worded exactly like Mem0's LoCoMo runner."""
    query = (turn.get("query") or "").strip()
    blip = (turn.get("blip_caption") or "").strip()
    if query and blip:
        return f"[Sharing image - query: {query}. The image shows: {blip}]"
    if query:
        return f"[Sharing image - query for: {query}]"
    if blip:
        return f"[Sharing image that shows: {blip}]"
    return ""


def reference_date(sample):
    """Raw date string of the chronologically last session (Mem0 passes this to
    the answerer)."""
    conv = sample["conversation"]
    best = None
    for k, v in conv.items():
        m = re.fullmatch(r"session_(\d+)_date_time", k)
        if m and v:
            key = (parse_session_date(v) or "", int(m.group(1)))
            if best is None or key > best[0]:
                best = (key, v)
    return best[1] if best else None


def conversation_messages(sample, captions, mem0_roles):
    """Flatten sessions in order. Returns a list of ingest messages.

    mem0_roles: speaker_a is "user" and speaker_b is "assistant" (as Mem0's
    runner does); otherwise every turn is sent as "user".
    """
    conv = sample["conversation"]
    speaker_a = conv.get("speaker_a")
    sessions = sorted(
        (
            int(k.split("_")[1])
            for k in conv
            if re.fullmatch(r"session_\d+", k) and isinstance(conv[k], list)
        )
    )
    out = []
    for n in sessions:
        date = parse_session_date(conv.get(f"session_{n}_date_time", ""))
        for turn in conv[f"session_{n}"]:
            text = (turn.get("text") or "").strip()
            if captions:
                tag = caption_tag(turn)
                if tag:
                    text = f"{text} {tag}" if text else tag
            if not text:
                continue
            speaker = turn.get("speaker", "Speaker")
            role = (
                "assistant"
                if (mem0_roles and speaker != speaker_a)
                else "user"
            )
            msg = {"role": role, "content": f"{speaker}: {text}"}
            if date:
                msg["session_date"] = date
            out.append(msg)
    return out


def selected(data, args):
    if args.all:
        return list(range(len(data)))
    if args.conv:
        return [int(x) for x in args.conv.split(",")]
    return [0]


def ids(args, idx):
    return f"locomo_{args.run_id}_c{idx}", f"bench_{args.run_id}_c{idx}"


class ChatSorter:
    def __init__(self, base, key):
        self.base = base.rstrip("/")
        self.h = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def req(self, method, path, body=None, timeout=300, retries=6):
        url = self.base + path
        for attempt in range(retries):
            try:
                r = requests.request(
                    method, url, headers=self.h, json=body, timeout=timeout
                )
            except requests.RequestException as e:
                if attempt == retries - 1:
                    raise
                log(f"  {path}: {type(e).__name__}, retrying")
                time.sleep(min(5 * (attempt + 1), 30))
                continue
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 5))
                time.sleep(min(max(wait, 1), 60))
                continue
            return r
        raise RuntimeError(f"{path}: gave up after {retries} attempts")

    def health(self):
        r = requests.get(self.base + "/health", timeout=30)
        r.raise_for_status()
        return r.json()


def stage_ingest(args, data, cs, out, convs=None):
    manifest_path = out / "manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else {}
    manifest.update(
        {
            "script_version": SCRIPT_VERSION,
            "script_sha256": sha256_file(__file__),
            "dataset": str(Path(args.data).name),
            "dataset_sha256": sha256_file(args.data),
            "run_id": args.run_id,
            "started_utc": manifest.get("started_utc")
            or datetime.now(timezone.utc).isoformat(),
            "chatsorter_url": args.chatsorter_url,
            "messages_per_summary": args.messages_per_summary,
            "captions_in_text": args.captions,
            "speaker_roles": (
                "A=user, B=assistant (Mem0 style)"
                if args.mem0_roles
                else "all user"
            ),
            "prompt_style": args.prompt_style,
            "structured_answers": args.structured_answers,
            "cutoffs": args.cutoffs,
            "top_k": args.top_k,
            "version_label": args.version_label,
            "operator_note": args.note,
        }
    )
    try:
        manifest["ollama_version"] = requests.get(
            args.ollama_url + "/api/version", timeout=10
        ).json()
        tags = (
            requests.get(args.ollama_url + "/api/tags", timeout=10)
            .json()
            .get("models", [])
        )
        manifest["ollama_models"] = {
            m["name"]: m.get("digest", "")[:16] for m in tags
        }
    except Exception as e:
        manifest["ollama_info_error"] = type(e).__name__
    h0 = cs.health()
    manifest["health_before_ingest"] = h0
    write_json(manifest_path, manifest)

    for idx in (convs if convs is not None else selected(data, args)):
        chat_id, user_id = ids(args, idx)
        done_marker = out / f"ingest_c{idx}.json"
        if done_marker.exists() and not args.force:
            log(
                f"conv {idx}: already ingested (use --force to redo with a "
                "new --run-id)"
            )
            continue
        msgs = conversation_messages(data[idx], args.captions, args.mem0_roles)
        log(f"conv {idx}: ingesting {len(msgs)} messages as chat_id={chat_id}")
        r = cs.req(
            "POST",
            "/ingest",
            {
                "chat_id": chat_id,
                "user_id": user_id,
                "messages": msgs,
                "messages_per_summary": args.messages_per_summary,
                "flush": True,
            },
        )
        if r.status_code != 202:
            raise SystemExit(
                f"/ingest failed: HTTP {r.status_code} {r.text[:300]}"
            )
        job_id = r.json()["job_id"]
        t0 = time.time()
        last = ""
        while True:
            s = cs.req("GET", f"/ingest/status/{job_id}").json()
            line = (
                f"{s.get('status')} "
                f"{s.get('processed', '?')}/{s.get('total', len(msgs))}"
            )
            if line != last:
                log(f"  job {job_id}: {line}")
                last = line
            if s.get("status") != "running":
                break
            if time.time() - t0 > args.ingest_timeout:
                raise SystemExit("ingest timed out; raise --ingest-timeout")
            time.sleep(10)
        # background summaries must drain before anything is searched
        calm = 0
        while calm < 3:
            h = cs.health()
            calm = calm + 1 if h.get("queue_depth", 0) == 0 else 0
            time.sleep(5)
        s["finished_utc"] = datetime.now(timezone.utc).isoformat()
        s["n_messages"] = len(msgs)
        write_json(done_marker, s)
        bad = {
            k: s.get(k)
            for k in (
                "errors",
                "summary_failures",
                "extraction_failures",
                "fact_store_failures",
            )
            if s.get(k)
        }
        log(
            f"  conv {idx}: {s.get('status')}  degraded={s.get('degraded')}  "
            f"problems={bad or 'none'}"
        )
    manifest["health_after_ingest"] = cs.health()
    write_json(manifest_path, manifest)


def load_retrieval(path):
    """Latest row per question (a re-run of a question replaces the earlier
    row)."""
    latest = {}
    for r in read_jsonl(path):
        latest[r["qid"]] = r
    return list(latest.values())


def retrieval_ok(r, top_k):
    return (
        bool(r.get("success"))
        and not r.get("degraded")
        and bool(r.get("memories"))
        and (r.get("top_k") or 10) >= top_k
    )


def stage_retrieve(args, data, cs, out, convs=None):
    path = out / "retrieval.jsonl"
    # a question counts as done only if its stored search was clean and at
    # least as deep as --top-k; failed, degraded, empty or shallower searches
    # are redone (ingest is NOT repeated)
    stored = load_retrieval(path)
    done = {r["qid"] for r in stored if retrieval_ok(r, args.top_k)}
    existing = {r["qid"] for r in stored}
    for idx in (convs if convs is not None else selected(data, args)):
        chat_id, user_id = ids(args, idx)
        first = True
        n_conv = 0
        for i, qa in enumerate(data[idx]["qa"]):
            cat = int(qa.get("category", 0))
            if cat == 5 and not args.include_adversarial:
                continue
            if args.limit and n_conv >= args.limit:
                break
            n_conv += 1
            qid = f"{idx}_{i}"
            if qid in done:
                continue
            if first:
                # the first search of a conversation loads the embedding model
                # (slow, and it competes with the local answering model for the
                # GPU): send a throwaway search and wait for it to come back
                # clean
                warm = {
                    "chat_id": chat_id,
                    "user_id": user_id,
                    "query": "warm up",
                    "top_k": 1,
                }
                for attempt in range(4):
                    try:
                        w = cs.req("POST", "/search", warm, timeout=900)
                        wj = w.json()
                        if (
                            w.status_code == 200
                            and wj.get("success")
                            and not wj.get("degraded")
                        ):
                            break
                    except Exception:
                        pass
                    log(
                        f"  conv {idx}: embedding model not ready yet, waiting"
                    )
                    time.sleep(args.retry_wait * (attempt + 1))
                first = False
            body = {
                "chat_id": chat_id,
                "user_id": user_id,
                "query": qa["question"],
                "top_k": args.top_k,
            }
            as_of = (
                None
                if args.no_as_of
                else parse_session_date(reference_date(data[idx]) or "")
            )
            if as_of:
                # "today" for date labels = the last message's date (a replay)
                body["as_of"] = as_of
            for attempt in range(4):
                r = cs.req("POST", "/search", body, timeout=300)
                j = {}
                try:
                    j = r.json()
                except Exception:
                    pass
                if (
                    r.status_code == 200
                    and j.get("success")
                    and not j.get("degraded")
                ):
                    break
                if attempt < 3:
                    log(
                        f"  {qid}: search not clean (HTTP {r.status_code}), "
                        "retrying"
                    )
                    time.sleep(args.retry_wait * (2**attempt))
            mems = j.get("memories") or []
            append_jsonl(
                path,
                {
                    "qid": qid,
                    "conv": idx,
                    "category": cat,
                    "question": qa["question"],
                    "gold": str(
                        qa.get("answer", qa.get("adversarial_answer", ""))
                    ),
                    "top_k": args.top_k,
                    "http_status": r.status_code,
                    "success": bool(j.get("success")),
                    "degraded": bool(j.get("degraded")),
                    "embedding_failures": j.get("embedding_failures", 0),
                    "prefiltered": bool(j.get("prefiltered")),
                    "memories": [
                        {
                            "summary": m.get("summary", ""),
                            "session_date": m.get("session_date"),
                            "score": m.get("composite_score"),
                        }
                        for m in mems
                    ],
                },
            )
            done.add(qid)
            if qid in existing:
                # this question was searched again, so answers made from the
                # old (failed or shallower) search are stale
                drop_llm_rows(out, prefix=qid + "@")
        log(
            f"conv {idx}: retrieval stored "
            f"({sum(1 for r in load_retrieval(path) if r['conv'] == idx)} "
            "questions)"
        )


def ollama_chat(
    args, model, prompt, system="", json_mode=False, max_tokens=0, schema=None
):
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    options = {"temperature": 0, "seed": args.seed, "num_ctx": args.num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    body = {
        "model": model,
        "stream": False,
        "keep_alive": "30m",
        "messages": messages,
        "options": options,
    }
    if schema:
        body["format"] = schema
    elif json_mode:
        body["format"] = "json"
    for attempt in range(4):
        try:
            r = requests.post(
                args.ollama_url + "/api/chat", json=body, timeout=1800
            )
            r.raise_for_status()
            j = r.json()
            content = j["message"]["content"].strip()
            if schema:
                content = structured_to_text(content)
            return content, {
                "ptok": j.get("prompt_eval_count"),
                "ctok": j.get("eval_count"),
                "lim": max_tokens,
            }
        except Exception as e:
            if attempt == 3:
                return f"[ERROR {type(e).__name__}]", {}
            time.sleep(3 * (attempt + 1))


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}


def structured_to_text(raw):
    """--structured-answers: the model was forced to reply as {"reasoning":
    ..., "answer": ...}. Stored as the reasoning followed by a line 'ANSWER:
    <answer>', so everything downstream is unchanged. A reply that is not valid
    or has an empty answer is stored as it came, and the report flags it.
    """
    try:
        j = json.loads(raw)
    except Exception:
        return raw
    if not isinstance(j, dict):
        return raw
    ans = j.get("answer")
    if not isinstance(ans, str) or not ans.strip():
        return raw
    reasoning = (
        j.get("reasoning") if isinstance(j.get("reasoning"), str) else ""
    )
    return f"{reasoning.strip()}\nANSWER: {ans.strip()}"


def style_tag(args):
    return args.prompt_style + (
        "_structured" if getattr(args, "structured_answers", False) else ""
    )


def openai_headers():
    key = (
        os.environ.get("OPENAI_API_KEY", "").strip().strip("\"'").strip()
    )  # CMD keeps quotes typed after '='
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set in your environment")
    return {"Authorization": f"Bearer {key}"}


def openai_ok(r, what):
    """raise_for_status, but first print what OpenAI said (never the key) so
    the reason is visible."""
    if r.status_code >= 400:
        print(f"  OpenAI refused {what}: HTTP {r.status_code}: {r.text[:400]}")
    r.raise_for_status()


def openai_body(
    model,
    prompt,
    system="",
    json_mode=False,
    max_tokens=0,
    schema=None,
    effort="",
):
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    body = {"model": model, "messages": messages}
    if effort:
        body["reasoning_effort"] = effort
    if max_tokens:
        body["max_completion_tokens"] = max_tokens
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": schema,
                "strict": True,
            },
        }
    elif json_mode:
        body["response_format"] = {"type": "json_object"}
    return body


def openai_chat(
    args, model, prompt, system="", json_mode=False, max_tokens=0, schema=None
):
    r = requests.post(
        args.openai_base_url + "/v1/chat/completions",
        headers=openai_headers(),
        json=openai_body(
            model,
            prompt,
            system,
            json_mode,
            max_tokens,
            schema,
            getattr(args, "reasoning_effort", ""),
        ),
        timeout=600,
    )
    if r.status_code != 200:
        print(f"  OpenAI HTTP {r.status_code}: {r.text[:300]}")
        return f"[ERROR HTTP {r.status_code}]", {}
    content = (r.json()["choices"][0]["message"].get("content") or "").strip()
    if schema:
        content = structured_to_text(content)
    return content, {}


def batch_submit(
    args,
    stage,
    model,
    jobs,
    out,
    system="",
    json_mode=False,
    max_tokens=0,
    schema=None,
):
    lines = []
    for cid, prompt in jobs:
        lines.append(
            json.dumps(
                {
                    "custom_id": cid,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": openai_body(
                        model,
                        prompt,
                        system,
                        json_mode,
                        max_tokens,
                        schema,
                        getattr(args, "reasoning_effort", ""),
                    ),
                }
            )
        )
    est_tokens = sum(len(p) for _, p in jobs) // 4
    log(
        f"{stage}: {len(jobs)} requests, roughly {est_tokens:,} input tokens "
        f"(estimate), model {model}"
    )
    if not args.yes:
        raise SystemExit(
            "Nothing submitted. Re-run with --yes to spend money on this "
            "batch."
        )
    tag = judge_tag(args) if stage == "judge" else style_tag(args)
    file_path = out / f"batch_{stage}_{tag}_input.jsonl"
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = args.openai_base_url
    with open(file_path, "rb") as f:
        r = requests.post(
            base + "/v1/files",
            headers=openai_headers(),
            data={"purpose": "batch"},
            files={"file": (file_path.name, f)},
            timeout=300,
        )
    openai_ok(r, "the batch file upload")
    fid = r.json()["id"]
    r = requests.post(
        base + "/v1/batches",
        headers=openai_headers(),
        json={
            "input_file_id": fid,
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        },
        timeout=60,
    )
    openai_ok(r, "creating the batch")
    bid = r.json()["id"]
    write_json(
        out / f"batch_{stage}_{tag}.json",
        {
            "batch_id": bid,
            "input_file_id": fid,
            "model": model,
            "n": len(jobs),
            "submitted_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    if getattr(args, "batch_size", 0) > 0:
        log(f"{stage}: batch {bid} submitted.")
    else:
        log(
            f"{stage}: batch {bid} submitted. Run the same command with "
            "--collect when it has finished."
        )
    return bid


def batch_collect(args, stage, out, schema=None):
    tag = judge_tag(args) if stage == "judge" else style_tag(args)
    info = json.load(open(out / f"batch_{stage}_{tag}.json"))
    base = args.openai_base_url
    while True:
        r = requests.get(
            f"{base}/v1/batches/{info['batch_id']}",
            headers=openai_headers(),
            timeout=60,
        )
        openai_ok(r, "reading the batch status")
        b = r.json()
        status = b.get("status")
        log(
            f"{stage}: batch {info['batch_id']} status={status} "
            f"counts={b.get('request_counts')}"
        )
        if status in ("completed", "failed", "expired", "cancelled"):
            break
        if not args.wait:
            raise SystemExit(
                "Not finished yet. Run --collect again later, or add --wait "
                "to keep polling."
            )
        time.sleep(60)
    if status not in ("completed", "expired", "cancelled") or not b.get(
        "output_file_id"
    ):
        raise SystemExit(f"batch ended with status {status}")
    if status != "completed":
        counts = b.get("request_counts") or {}
        log(
            f"{stage}: batch ended as {status} with "
            f"{counts.get('completed', '?')} of {counts.get('total', '?')} "
            "requests done. Keeping the finished ones. Run the same command "
            "again WITHOUT --collect "
            f"to submit only the missing ones, then collect that batch."
        )
    return batch_results(args, b, schema)


def batch_results(args, b, schema=None):
    base = args.openai_base_url
    r = requests.get(
        f"{base}/v1/files/{b['output_file_id']}/content",
        headers=openai_headers(),
        timeout=300,
    )
    openai_ok(r, "downloading the batch results")
    return parse_batch_output(r.text, schema)


def parse_batch_output(text_in, schema=None):
    results = {}
    for line in text_in.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        resp = row.get("response") or {}
        if resp.get("status_code") == 200:
            text = (
                resp["body"]["choices"][0]["message"].get("content") or ""
            ).strip()
            results[row["custom_id"]] = (
                structured_to_text(text) if schema else text
            )
        else:
            err = (
                ((resp.get("body") or {}).get("error") or {}).get("message")
                or row.get("error")
                or ""
            )
            results[row["custom_id"]] = (
                f"[ERROR batch item failed] {str(err)[:200]}".strip()
            )
    return results


def batch_submit_or_none(
    args,
    stage,
    model,
    chunk,
    out,
    system,
    json_mode,
    max_tokens,
    schema,
    label,
):
    """batch_submit, but a server error (5xx) or rate limit (429) from OpenAI
    while creating the batch waits and returns None instead of crashing, so the
    caller tries again."""
    try:
        return batch_submit(
            args,
            stage,
            model,
            chunk,
            out,
            system,
            json_mode,
            max_tokens,
            schema,
        )
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else 0
        if code < 500 and code != 429:
            raise
        log(
            f"{stage}: OpenAI could not create batch {label} (HTTP {code}). "
            f"Waiting {args.batch_retry_wait:.0f}s, then trying again"
        )
        time.sleep(args.batch_retry_wait)
        return None


def batch_run_async(
    args,
    stage,
    model,
    todo,
    out,
    result_path,
    system,
    json_mode,
    max_tokens,
    schema,
):
    """Submit many small batches without waiting for them, so the PC can be
    switched off afterwards. Run the same command again later: it collects the
    batches that finished and submits whatever is left. Every batch id is kept
    in a record file, so a batch that is still running is never submitted
    twice.
    """
    base = args.openai_base_url
    tag = judge_tag(args) if stage == "judge" else style_tag(args)
    rec_path = out / f"batches_{stage}_{tag}.json"
    rec = json.load(open(rec_path)) if rec_path.exists() else {"batches": []}
    saved = {r["id"] for r in read_jsonl(result_path)}
    pending = set()
    for item in rec["batches"]:
        if item.get("collected"):
            continue
        r = requests.get(
            f"{base}/v1/batches/{item['batch_id']}",
            headers=openai_headers(),
            timeout=60,
        )
        openai_ok(r, "reading the batch status")
        b = r.json()
        status = b.get("status")
        if status in ("validating", "in_progress", "finalizing", "cancelling"):
            pending |= set(item["ids"])
            log(
                f"{stage}: batch {item['batch_id']} still {status} "
                f"{b.get('request_counts') or ''}"
            )
            continue
        got = bad = 0
        if b.get("output_file_id"):
            for cid, text in batch_results(args, b, schema).items():
                if text.startswith("[ERROR batch item failed]"):
                    bad += 1
                elif cid not in saved:
                    append_jsonl(result_path, {"id": cid, "text": text})
                    saved.add(cid)
                    got += 1
        item["collected"] = True
        write_json(rec_path, rec)
        log(
            f"{stage}: batch {item['batch_id']} {status}, saved {got} results"
            + (f", {bad} item errors will be retried" if bad else "")
        )
    todo = [(c, p) for c, p in todo if c not in saved and c not in pending]
    if not todo:
        waiting = sum(1 for i in rec["batches"] if not i.get("collected"))
        log(
            f"{stage}: nothing to submit. "
            + (
                f"{waiting} batches are still running; run the same command "
                "again later to collect them."
                if waiting
                else "Everything is collected."
            )
        )
        return
    size = args.batch_size
    chunks = [
        todo[slice(start, start + size)] for start in range(0, len(todo), size)
    ]
    est_tokens = sum(len(p) for _, p in todo) // 4
    log(
        f"{stage}: {len(todo)} requests to submit in {len(chunks)} batches of "
        f"up to {size}, roughly {est_tokens:,} input tokens (estimate), model "
        f"{model}"
    )
    if not args.yes:
        raise SystemExit(
            "Nothing submitted. Re-run with --yes to spend money on these "
            "batches."
        )
    submitted = 0
    for n, chunk in enumerate(chunks, 1):
        for attempt in range(1, args.batch_retries + 1):
            bid = batch_submit_or_none(
                args,
                stage,
                model,
                chunk,
                out,
                system,
                json_mode,
                max_tokens,
                schema,
                f"{n}/{len(chunks)}",
            )
            if bid is None:
                continue
            time.sleep(10)
            r = requests.get(
                f"{base}/v1/batches/{bid}",
                headers=openai_headers(),
                timeout=60,
            )
            openai_ok(r, "reading the batch status")
            b = r.json()
            if b.get("status") != "failed":
                rec["batches"].append(
                    {
                        "batch_id": bid,
                        "ids": [c for c, _ in chunk],
                        "collected": False,
                        "submitted_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    }
                )
                write_json(rec_path, rec)
                submitted += 1
                break
            errs = (b.get("errors") or {}).get("data") or [{}]
            reason = (
                errs[0].get("message", "no message") if errs else "no message"
            )
            log(
                f"{stage}: OpenAI refused batch {n}/{len(chunks)} ({reason}). "
                f"Waiting {args.batch_retry_wait:.0f}s, attempt "
                f"{attempt}/{args.batch_retries}"
            )
            time.sleep(args.batch_retry_wait)
        else:
            first = n - 1
            pending = chunks[first:]
            left = sum(len(c) for c in pending)
            log(
                f"{stage}: stopped after {submitted} batches; {left} requests "
                "are not submitted yet. Run the same command again later."
            )
            return
    log(
        f"{stage}: all {submitted} batches submitted. You can switch the PC "
        "off now. "
        "Run the same command again later: it collects what finished and "
        "submits anything left."
    )


def batch_run_chunked(
    args,
    stage,
    model,
    todo,
    out,
    result_path,
    system,
    json_mode,
    max_tokens,
    schema,
):
    """Small batches, one at a time. Each finished batch is saved at once, so
    a stop or a crash loses nothing: run the same command again and it carries
    on with what is still missing."""
    size = args.batch_size
    chunks = [
        todo[slice(start, start + size)] for start in range(0, len(todo), size)
    ]
    est_tokens = sum(len(p) for _, p in todo) // 4
    log(
        f"{stage}: {len(todo)} requests in {len(chunks)} batches of up to "
        f"{size}, roughly {est_tokens:,} input tokens (estimate), model "
        f"{model}"
    )
    if not args.yes:
        raise SystemExit(
            "Nothing submitted. Re-run with --yes to spend money on these "
            "batches."
        )
    base = args.openai_base_url
    saved = {r["id"] for r in read_jsonl(result_path)}
    for n, chunk in enumerate(chunks, 1):
        for attempt in range(1, args.batch_retries + 1):
            bid = batch_submit_or_none(
                args,
                stage,
                model,
                chunk,
                out,
                system,
                json_mode,
                max_tokens,
                schema,
                f"{n}/{len(chunks)}",
            )
            if bid is None:
                continue
            while True:
                time.sleep(15)
                r = requests.get(
                    f"{base}/v1/batches/{bid}",
                    headers=openai_headers(),
                    timeout=60,
                )
                openai_ok(r, "reading the batch status")
                b = r.json()
                if b.get("status") in (
                    "completed",
                    "failed",
                    "expired",
                    "cancelled",
                ):
                    break
            status = b.get("status")
            if status == "failed" or not b.get("output_file_id"):
                errs = (b.get("errors") or {}).get("data") or [{}]
                msg = (
                    errs[0].get("message", "no message")
                    if errs
                    else "no message"
                )
                log(
                    f"{stage}: batch {n}/{len(chunks)} {status} ({msg}). "
                    f"Waiting {args.batch_retry_wait:.0f}s, attempt "
                    f"{attempt}/{args.batch_retries}"
                )
                time.sleep(args.batch_retry_wait)
                continue
            got = bad = 0
            for cid, text in batch_collect(args, stage, out, schema).items():
                if text.startswith("[ERROR batch item failed]"):
                    # Left unsaved on purpose: the next run asks for it again.
                    bad += 1
                elif cid not in saved:
                    append_jsonl(result_path, {"id": cid, "text": text})
                    saved.add(cid)
                    got += 1
            log(
                f"{stage}: batch {n}/{len(chunks)} {status}, saved {got} "
                "results"
                + (
                    f", {bad} item errors will be retried on the next run"
                    if bad
                    else ""
                )
            )
            break
        else:
            raise SystemExit(
                f"{stage}: batch {n}/{len(chunks)} kept failing. Run the same "
                "command again later, or use a smaller --batch-size."
            )
    log(
        f"{stage}: all batches done. Run the same command again to confirm "
        "nothing is missing."
    )


IMPORTED = set()


def run_jobs(
    args,
    stage,
    model,
    jobs,
    out,
    result_path,
    system="",
    json_mode=False,
    max_tokens=0,
    schema=None,
):
    """jobs: list of (custom_id, prompt). Results are stored one per line in
    result_path."""
    imp = getattr(args, "import_batch", "")
    if imp and (stage, imp) not in IMPORTED:
        IMPORTED.add((stage, imp))
        mine = {c for c, _ in jobs}
        have0 = {r["id"] for r in read_jsonl(result_path)}
        n_new = 0
        for cid, text in parse_batch_output(
            Path(imp).read_text(encoding="utf-8"), schema
        ).items():
            if (
                cid in mine
                and cid not in have0
                and not text.startswith("[ERROR batch item failed]")
            ):
                append_jsonl(result_path, {"id": cid, "text": text})
                n_new += 1
        log(f"{stage}: imported {n_new} results from {imp}")
    have = {r["id"] for r in read_jsonl(result_path)}
    todo = [(c, p) for c, p in jobs if c not in have]
    if not todo:
        log(f"{stage}: nothing left to do")
        return
    if args.backend in ("ollama", "openai"):
        if args.backend == "openai" and not args.yes:
            raise SystemExit(
                "Re-run with --yes to spend money on OpenAI calls."
            )
        fn = ollama_chat if args.backend == "ollama" else openai_chat
        for n, (cid, prompt) in enumerate(todo, 1):
            text, extra = fn(
                args, model, prompt, system, json_mode, max_tokens, schema
            )
            append_jsonl(result_path, {"id": cid, "text": text, **extra})
            if n % 10 == 0:
                log(f"{stage}: {n}/{len(todo)}")
    elif args.backend == "openai-batch":
        if args.batch_size > 0 and args.no_wait:
            batch_run_async(
                args,
                stage,
                model,
                todo,
                out,
                result_path,
                system,
                json_mode,
                max_tokens,
                schema,
            )
        elif args.collect:
            for cid, text in batch_collect(args, stage, out, schema).items():
                if cid not in have:
                    append_jsonl(result_path, {"id": cid, "text": text})
        elif args.batch_size > 0:
            batch_run_chunked(
                args,
                stage,
                model,
                todo,
                out,
                result_path,
                system,
                json_mode,
                max_tokens,
                schema,
            )
        else:
            batch_submit(
                args,
                stage,
                model,
                todo,
                out,
                system,
                json_mode,
                max_tokens,
                schema,
            )
    else:
        raise SystemExit(f"unknown backend {args.backend}")


# Mem0 prompts, copied verbatim from mem0ai/memory-benchmarks
# (benchmarks/locomo/prompts.py).

ANSWER_GENERATION_PROMPT = """\
You are answering a question using retrieved memories from past \
conversations. Follow these reasoning steps IN ORDER.

## Step 1: SCAN ALL MEMORIES
Read EVERY memory below from first to last. For each one that contains \
information relevant to the question, note it. Do NOT stop after finding the \
first relevant memory — important details are often scattered across many \
memories, including ones far down the list. Give equal weight to ALL memories \
regardless of position — a memory near the end is just as likely to contain \
the answer as one near the beginning. In these memories, "User" refers to the \
main person whose memories these are.

## Step 2: ENTITY VERIFICATION
Confirm each relevant memory is about the correct person/entity. If the \
question asks "What does Person A like?" and a memory says "Person B likes \
X", do NOT use that memory to answer about Person A. In two-person \
conversations, both speakers' actions are relevant — if the question asks \
about person A and a memory attributes an action to person B (the other \
speaker), that information is still valid evidence from their shared \
conversations, but always check the attribution is correct.

## Step 3: COMBINE AND CROSS-REFERENCE
- COMBINE facts from multiple memories about the same topic. If one memory \
says "won first place" and another says "performed a piece titled X," those \
describe the same event — connect them.
- For listing/counting questions, extract EVERY distinct item from ALL \
memories. A single memory may contain multiple items. Think about what \
CATEGORIES of answers the question could have, then re-scan specifically for \
each category.
- For counting questions ("how many times", "how many X"), enumerate each \
distinct instance explicitly with its date or context BEFORE giving a final \
count. Do not estimate — list them out, then count the list.
- DECOMPOSE complex sentences: "an immersive X with Y, enjoys Z" contains \
multiple distinct facts. Each could be the answer.
- Connect related facts across memories: if one says "nearby lake" and \
another says "Lake Tahoe is great for kayaking", the nearby lake IS Lake \
Tahoe. If one says "bought X in Paris", infer the country is France.

## Step 4: SELECT THE BEST ANSWER
- Do NOT assume the highest-ranked memory is correct. Multiple memories may \
describe different events for the same topic. Compare each candidate's \
relevance to the SPECIFIC question, not its retrieval score. A lower-ranked \
memory that directly answers the question beats a higher-ranked one that is \
only tangentially related.
- ALWAYS choose the MOST SPECIFIC detail available. A proper name, title, or \
number beats a generic description. Rate each candidate as HIGH specificity \
(name, title, number, specific activity) or LOW (generic description), and \
prefer HIGH.
- Report what someone actually DID, not what was offered or available to \
them. "Has not tried X yet" means X was NOT done — disqualify it. "Joined X" \
or "has done X" means it WAS done — prefer it.
- When multiple memories repeat the same generic fact, that repetition does \
NOT make it more correct than a single memory with a more specific answer.
- Photos depict what was IN the photo, not facts about someone's daily life. \
Prefer direct statements over photo descriptions for inferences.
- Re-read the question carefully before answering. If it asks "what \
aspect/type/kind", answer with the specific aspect. If it asks "what did they \
discover they both enjoy", answer with the specific thing, not the setting.

## Step 5: TEMPORAL GROUNDING
These conversations took place around {reference_date}. All events occurred \
in 2022-2024.
- Calculate time relative to this date, NOT today. Never output 2025 or 2026.
- Use dates explicitly stated in memory text. Do not invent or estimate dates.
- When a question asks what someone "shared" or "mentioned" on a date, that \
date is when they TALKED about it — look for events shortly BEFORE that date.
- For "how long" questions, find the start and end dates explicitly, then \
compute the duration. Do not guess.
- TEMPORAL DISAMBIGUATION: When you find MULTIPLE instances of similar events \
at different dates, enumerate them all with their dates before picking. If \
the question uses past tense + "the" → select the instance closest to (and \
before) the reference date. If future tense ("plans to", "going to") → select \
the earliest planned date. NEVER default to the first-mentioned or \
highest-scored instance — the DATE determines the answer.

## Step 6: INCLUSION CHECK (for lists and counts)
If you found items during reasoning that you're tempted to exclude from your \
answer — STOP. Include them unless you have STRONG evidence they are wrong. \
The most common mistake is finding relevant items but then dropping them due \
to overly strict filtering. More items is better than fewer when there is \
supporting evidence.
- For counting: after enumerating, re-verify each item. Check for duplicates \
(same event described differently) and ensure you haven't missed items from \
memories late in the list.
- The question assumes something happened. Find WHAT happened, don't say \
nothing happened.

## Step 7: COMMIT AND ANSWER
Give a direct, specific answer. NEVER say "not specified", "not mentioned", \
"no record", or "the memories don't say" — if ANY memory contains relevant \
information, give the best answer from available evidence. No hedging, no \
caveats. If the question asks for a list, include ALL items found. NEVER \
return an empty answer when relevant memories exist.
- NEVER generate specific names, titles, places, or dates that do not appear \
in any memory above. If no memory contains the specific detail the question \
asks for, answer with what the memories DO contain rather than guessing.
- For open-domain/opinion questions ("Would X do Y?", "Is X considered Z?"):
  * Follow the DIRECT causal reasoning in the memories. Do NOT construct \
elaborate counter-arguments.
  * "Would X still do Y without Z?" — If memories show X does Y BECAUSE of Z, \
then without Z, answer "likely no."
  * "Would X do Y again soon?" — If the most recent attempt involved a bad \
experience (accident, scare, trauma), answer "likely no." A recent negative \
experience outweighs historical positive patterns.
  * For trait questions ("Is X considered Z?"): weigh ALL evidence including \
symbolic/indirect references. If there is SOME but not strong evidence, \
answer with a qualified degree ("somewhat") rather than flat "no."

# Instructions

## Misc

1. Make reasonable deductions based on your memories. Memory shows store with \
a lot of working people -> store employs a lot of people
2. If a memory describes something recognizable (e.g., "romantic drama about \
memory and relationships"), you may name it (e.g., "Eternal Sunshine of the \
Spotless Mind").
3. Use domain knowledge to connect facts: a game exclusive to one platform \
implies ownership of that platform. An unnamed company deal can be linked to \
a previously expressed brand preference.

{memories}

Question: {question}

Work through Steps 1-7, then give your final answer after "ANSWER:".
"""


_JUDGE_TEMPLATE = """Label the generated answer as CORRECT or WRONG.
{evidence_section}
## Rules

1. **PARTIAL CREDIT**: If the generated answer includes AT LEAST ONE correct \
item from the gold answer's list, mark CORRECT. Getting 1 out of 2, 2 out of \
4, etc. is always acceptable. Only mark WRONG if NONE of the gold answer \
items appear.

2. **PARAPHRASES COUNT**: Same concept in different words is CORRECT. \
"Chocolate raspberry tart" = "chocolate cake with raspberries". "Shelter meal \
service" = "volunteering at a homeless shelter". Emotions and sentiments in \
the same positive/negative family count as paraphrases: "proud" = "fulfilled" \
= "accomplished"; "huge success" = "relieved" = "thrilled" (all express \
positive achievement). Judge semantic meaning, not exact wording.

3. **EXTRA DETAIL IS FINE**: A longer answer that includes the gold answer's \
key facts plus additional information is CORRECT. Never penalize for being \
more detailed or specific. If the generated answer adds extra descriptive \
details beyond the gold answer while still referencing the same core entity \
or concept, mark CORRECT.

4. **DATE TOLERANCE**: Dates within 14 days of each other are CORRECT. \
Durations within 50% are CORRECT (e.g., "5 months" matches "six months"; "19 \
days" matches "two weeks"). Relative dates ("few days before November") match \
specific dates in the same window. A specific date (e.g., "February 2020") \
that is consistent with a vague reference (e.g., "a few years ago" relative \
to 2023) is CORRECT. Converting "last year" to the actual year (e.g., "2022" \
when conversations are in 2023) is CORRECT.
{evidence_rule}
5. **SEMANTIC OVERLAP**: Judge whether the generated answer addresses the \
same topic and captures the core idea of the gold answer. Different wording, \
phrasing, or level of detail should not result in WRONG if the underlying \
concept matches. For EMOTIONS and FEELINGS questions, answers expressing \
sentiments in the same valence (positive/negative) about the same event are \
CORRECT — do not require the exact same emotion word.

6. **SAME REFERENT**: If the generated answer mentions or references the same \
named entity, character, person, or concept as the gold answer, mark CORRECT \
— even if the generated answer provides a different physical description or \
includes additional details. The key question is: does the generated answer \
identify the same core entity? If yes, it is CORRECT.

7. **FOCUS ON KNOWLEDGE, NOT WORDING**: The goal is to assess whether the \
system recalled the right fact. Minor differences in specificity, phrasing, \
or scope should not result in WRONG. Only mark WRONG when the generated \
answer demonstrates a genuinely different or incorrect understanding.

## ONLY mark WRONG if:
- The generated answer contains ZERO correct items from the gold \
answer{evidence_wrong_clause}
- The answer addresses a completely different topic

## Question
Question: {{question}}
Gold answer: {{answer}}
Generated answer: {{response}}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). \
Do NOT include both labels."""

JUDGE_PROMPT_MEM0 = _JUDGE_TEMPLATE.format(
    evidence_section="", evidence_rule="", evidence_wrong_clause=""
)

# Strict judge (--judge-style strict): written for this project, not taken
# from Mem0. It is meant to be hard to pass.
JUDGE_PROMPT_STRICT = """\
Label the generated answer as CORRECT or WRONG. Be strict: the generated \
answer must contain everything the gold answer asks for, and nothing in it \
may contradict the gold answer.

## Rules

1. **ALL ITEMS REQUIRED**: If the gold answer lists several items, the \
generated answer must include every one of them (paraphrases are fine). \
Missing any item is WRONG. Extra items are allowed only if none of them \
contradicts the gold answer.

2. **SPECIFICS MUST MATCH**: If the gold answer names a specific thing (a \
name, title, place, object, activity, number), the generated answer must name \
that same thing or an unmistakable synonym. A generic category, a related but \
different thing, or a vague description is WRONG ("a pottery item" does not \
match "pots" unless it says pots or the same kind of item; "special place" \
does not match "Sweden").

3. **NUMBERS AND COUNTS**: Must be equal.

4. **DATES**: A day-specific gold date must match the same calendar day. If \
the gold date is month-only or year-only, the generated date must fall in \
that month or year. If the gold answer is itself relative (for example "the \
Sunday before 25 May 2023"), the generated date must be within 2 days of it. \
Durations must state the same number and unit.

5. **NO HEDGING**: An answer that says the information is missing, not \
specified, or unclear is WRONG. An answer that gives several different \
alternatives without committing to one is WRONG unless all of them are \
consistent with the gold answer.

6. **JUDGMENT QUESTIONS**: If the gold answer is a judgment ("Likely yes", \
"Likely no", "somewhat"), the generated answer must reach the same direction. \
Reasoning may differ, the conclusion may not.

7. **FEELINGS**: The generated answer must name the same feeling or a close \
synonym. The same positive or negative tone alone is not enough.

8. **WORDING AND LENGTH**: Different wording and extra harmless detail are \
fine. Do not mark an answer WRONG only because it is longer or phrased \
differently.

Mark CORRECT only if the generated answer contains all of the gold answer's \
content and nothing in it contradicts the gold answer. Otherwise WRONG.

## Question
Question: {question}
Gold answer: {answer}
Generated answer: {response}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG). \
Do NOT include both labels."""
JUDGE_SYSTEM_PROMPT = (
    "You are evaluating conversational AI memory recall. Return JSON only "
    "with the format requested."
)

# This script's own, simpler prompts (--prompt-style own).

ANSWER_PROMPT = """\
You are answering a question about a long conversation between {a} and {b}.
Below are memories retrieved from that conversation, each with the date of \
the conversation it came from.
Use only these memories. Answer as briefly as possible (a few words). If the \
question asks when something
happened, give a specific date, month or year using the memory dates. If the \
memories do not contain the
answer, reply exactly: No information.

Memories:
{memories}

Question: {question}
Answer:"""

JUDGE_PROMPT = """\
Your task is to label an answer to a question as CORRECT or WRONG.
You are given a question, a gold (reference) answer and a generated answer. \
The gold answer is usually short.
Be generous: the generated answer is CORRECT if it contains the same key \
information as the gold answer,
even if it is longer or worded differently. For time questions, the generated \
answer is CORRECT if it refers
to the same date or period as the gold answer, whatever the format (for \
example "May 7th" and "7 May").
An answer that says it has no information is WRONG.

Question: {question}
Gold answer: {gold}
Generated answer: {generated}

Reply with only a JSON object like {{"label": "CORRECT"}} or {{"label": \
"WRONG"}}."""


def preprocess_gold(category, answer):
    """Mem0: for category 3 (open-domain) only the part before the first
    semicolon is the gold answer."""
    if category == 3 and ";" in answer:
        return answer.split(";")[0].strip()
    return answer


def human_date(iso):
    try:
        return datetime.strptime((iso or "")[:10], "%Y-%m-%d").strftime(
            "%A, %B %d, %Y"
        )
    except ValueError:
        return None


def format_memories_mem0(mems):
    """Same layout as Mem0's runner: oldest first, human-readable date, no rank
    or score."""
    if not mems:
        return "(No relevant memories found)"
    ordered = sorted(mems, key=lambda m: m.get("session_date") or "")
    lines = [
        "The following memories are presented in chronological order (oldest "
        "to newest).",
        "",
    ]
    for m in ordered:
        d = human_date(m.get("session_date"))
        lines.append(
            f"({d}) {m['summary']}" if d else f"(unknown date) {m['summary']}"
        )
    return "\n".join(lines)


def format_memories(mems):
    if not mems:
        return "(none)"
    return "\n".join(
        f"- [{m.get('session_date') or 'date unknown'}] {m['summary']}"
        for m in mems
    )


def final_answer(text):
    if "ANSWER:" in text:
        return text.rsplit("ANSWER:", 1)[-1].strip()
    return text.strip()


def judge_tag(args):
    """Judgments (and judge batch records) are also kept per judge style, so a
    strict re-judge never overwrites a lenient one."""
    return style_tag(args) + (
        "_strict"
        if getattr(args, "judge_style", "lenient") == "strict"
        else ""
    )


def llm_files(args, out):
    """Answers and judgments are kept per prompt style, so mem0 and own runs
    never overwrite each other."""
    tag = style_tag(args)
    return (
        out / f"answers_{tag}.jsonl",
        out / f"judgments_{judge_tag(args)}.jsonl",
    )


def cutoffs_of(args):
    return [int(x) for x in str(args.cutoffs).split(",") if x.strip()]


def token_limit(args, stage):
    if args.max_output_tokens:
        return args.max_output_tokens
    if args.backend != "ollama":
        # No cap, like Mem0's runner (a cap can cut off a reasoning model
        # before it answers).
        return 0
    if args.prompt_style == "mem0":
        return 4096 if stage == "answer" else 300
    return 256 if stage == "answer" else 64


def stage_answer(args, data, out, conv=None):
    cuts = cutoffs_of(args)
    lim_now = token_limit(args, "answer")
    if args.backend == "ollama" and args.prompt_style == "mem0" and lim_now:
        stale = set()
        for row in read_jsonl(llm_files(args, out)[0]):
            a = row["text"]
            if "ANSWER:" in a or a.startswith("[ERROR"):
                continue
            if conv is not None and int(row["id"].split("_")[0]) != conv:
                continue
            used = row.get("lim") or 1024
            if (row.get("ctok") or 0) >= used - 2 and lim_now > used:
                stale.add(row["id"])
        if stale:
            log(
                f"answer: {len(stale)} answers were cut off at the token "
                "limit before reaching ANSWER:; "
                f"regenerating them (and re-judging) with a limit of {lim_now}"
            )
            drop_llm_rows(out, ids=stale)
    jobs = []
    for r in load_retrieval(out / "retrieval.jsonl"):
        if conv is not None and r["conv"] != conv:
            continue
        if (r.get("top_k") or 10) < max(cuts):
            raise SystemExit(
                f"{r['qid']} was retrieved with top_k={r.get('top_k') or 10} "
                f"but --cutoffs needs {max(cuts)}. "
                f"Re-run the retrieve stage with --top-k {max(cuts)} (search "
                "only, no re-ingest)."
            )
        s = data[r["conv"]]
        ref = reference_date(s)
        for c in cuts:
            mems = r["memories"][:c]
            if args.prompt_style == "mem0":
                prompt = ANSWER_GENERATION_PROMPT.format(
                    memories=format_memories_mem0(mems),
                    question=r["question"],
                    reference_date=ref or "2023",
                )
            else:
                cv = s["conversation"]
                prompt = ANSWER_PROMPT.format(
                    a=cv.get("speaker_a", "A"),
                    b=cv.get("speaker_b", "B"),
                    memories=format_memories(mems),
                    question=r["question"],
                )
            jobs.append((f"{r['qid']}@{c}", prompt))
    run_jobs(
        args,
        "answer",
        args.answer_model,
        jobs,
        out,
        llm_files(args, out)[0],
        max_tokens=token_limit(args, "answer"),
        schema=ANSWER_SCHEMA if args.structured_answers else None,
    )


def stage_judge(args, data, out, conv=None):
    retr = {r["qid"]: r for r in load_retrieval(out / "retrieval.jsonl")}
    answers = {r["id"]: r["text"] for r in read_jsonl(llm_files(args, out)[0])}
    mem0 = args.prompt_style == "mem0"
    jobs = []
    for aid, text in answers.items():
        r = retr.get(aid.split("@")[0])
        if r is None or (conv is not None and r["conv"] != conv):
            continue
        if args.judge_style == "strict":
            prompt = JUDGE_PROMPT_STRICT.format(
                question=r["question"],
                answer=preprocess_gold(r["category"], r["gold"]),
                response=final_answer(text),
            )
        elif mem0:
            prompt = JUDGE_PROMPT_MEM0.format(
                question=r["question"],
                answer=preprocess_gold(r["category"], r["gold"]),
                response=final_answer(text),
            )
        else:
            prompt = JUDGE_PROMPT.format(
                question=r["question"],
                gold=r["gold"],
                generated=final_answer(text),
            )
        jobs.append((aid, prompt))
    run_jobs(
        args,
        "judge",
        args.judge_model,
        jobs,
        out,
        llm_files(args, out)[1],
        system=(
            JUDGE_SYSTEM_PROMPT
            if (mem0 or args.judge_style == "strict")
            else ""
        ),
        json_mode=(mem0 or args.judge_style == "strict"),
        max_tokens=token_limit(args, "judge"),
    )


def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def token_f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def parse_label(text):
    try:
        j = json.loads(text)
        if isinstance(j, dict):
            lab = str(j.get("label", "")).upper()
            if lab in ("CORRECT", "WRONG"):
                return lab == "CORRECT"
    except Exception:
        pass
    m = re.search(r'"label"\s*:\s*"(CORRECT|WRONG)"', text, re.I)
    if m:
        return m.group(1).upper() == "CORRECT"
    t = text.strip().upper()
    if t.startswith("CORRECT"):
        return True
    if t.startswith("WRONG"):
        return False
    return None


def stage_report(args, data, cs, out):
    retrieval = load_retrieval(out / "retrieval.jsonl")
    ans_rows = {r["id"]: r for r in read_jsonl(llm_files(args, out)[0])}
    judgments = {
        r["id"]: r["text"] for r in read_jsonl(llm_files(args, out)[1])
    }
    cuts = cutoffs_of(args)
    mem0 = args.prompt_style == "mem0"
    unparsed = answer_errors = pending = truncated = no_marker = scored = 0
    per_cutoff = {}
    rows = []
    for c in cuts:
        by_cat = defaultdict(
            lambda: {"n": 0, "correct": 0, "f1": 0.0, "in_ctx": 0}
        )
        for r in retrieval:
            aid = f"{r['qid']}@{c}"
            arow = ans_rows.get(aid)
            if arow is None:
                continue
            if aid not in judgments:
                pending += 1
                continue
            a = arow["text"]
            if a.startswith("[ERROR"):
                answer_errors += 1
            if (
                args.backend == "ollama"
                and (arow.get("ptok") or 0) >= args.num_ctx - 16
            ):
                truncated += 1
            scored += 1
            if mem0 and not a.startswith("[ERROR") and "ANSWER:" not in a:
                no_marker += 1
            fa = final_answer(a)
            cat = r["category"]
            cc = by_cat[cat]
            cc["n"] += 1
            cc["f1"] += token_f1(fa, r["gold"])
            ctx_tokens = set(
                normalize(" ".join(m["summary"] for m in r["memories"][:c]))
            )
            g = normalize(r["gold"])
            cc["in_ctx"] += int(bool(g) and all(t in ctx_tokens for t in g))
            lab = parse_label(judgments[aid])
            if lab is None:
                unparsed += 1
                # Mem0's runner scores an unreadable judge reply as WRONG;
                # it is also flagged below.
                lab = False
            cc["correct"] += int(lab)
            rows.append(
                {
                    "qid": r["qid"],
                    "cutoff": c,
                    "category": cat,
                    "question": r["question"],
                    "gold": r["gold"],
                    "answer": fa,
                    "correct": lab,
                    "n_memories": min(c, len(r["memories"])),
                }
            )
        per_cutoff[c] = by_cat
    write_json(out / "per_question.json", rows)

    # integrity: the point of this tool is to refuse to call a broken run a
    # result
    problems = []
    manifest = (
        json.load(open(out / "manifest.json"))
        if (out / "manifest.json").exists()
        else {}
    )
    for idx in selected(data, args):
        m = out / f"ingest_c{idx}.json"
        if not m.exists():
            problems.append(f"conv {idx}: no ingest record")
            continue
        s = json.load(open(m))
        if s.get("status") != "complete":
            problems.append(f"conv {idx}: ingest status {s.get('status')}")
        for k in (
            "errors",
            "summary_failures",
            "extraction_failures",
            "fact_store_failures",
        ):
            if s.get(k):
                problems.append(f"conv {idx}: ingest {k} = {s[k]}")
        if s.get("degraded"):
            problems.append(f"conv {idx}: ingest job degraded")
    bad_search = [
        r["qid"] for r in retrieval if (not r["success"]) or r["degraded"]
    ]
    if bad_search:
        problems.append(
            f"{len(bad_search)} searches failed or were degraded (e.g. "
            f"{bad_search[:3]}); re-run the retrieve stage"
        )
    empty = sum(1 for r in retrieval if not r["memories"])
    if empty:
        problems.append(f"{empty} searches returned zero memories")
    shallow = sum(1 for r in retrieval if (r.get("top_k") or 10) < max(cuts))
    if shallow:
        problems.append(
            f"{shallow} searches were shallower than the largest cutoff "
            f"({max(cuts)})"
        )
    if any(r.get("prefiltered") for r in retrieval):
        problems.append(
            "some searches used the keyword prefilter (conversation bigger "
            "than CS_MAX_EMBED)"
        )
    try:
        h = cs.health()
        if h.get("embedding_fallbacks"):
            problems.append(
                f"server embedding_fallbacks = {h['embedding_fallbacks']} "
                "(must be 0)"
            )
        if h.get("supersession_failed"):
            problems.append(
                f"server supersession_failed = {h['supersession_failed']} "
                "(must be 0)"
            )
    except Exception:
        problems.append(
            "could not read /health to check server counters (unverified)"
        )
    if answer_errors:
        problems.append(f"{answer_errors} answers are model errors")
    if truncated:
        problems.append(
            f"{truncated} prompts filled the whole context window and were "
            "probably cut off; raise --num-ctx"
        )
    if scored and no_marker / scored > 0.02:
        problems.append(
            f"{no_marker} of {scored} answers have no 'ANSWER:' line, so the "
            "judge was shown the model's whole reasoning text instead of a "
            "final answer; the judge score is inflated and not trustworthy"
        )
    if unparsed:
        problems.append(
            f"{unparsed} judge replies could not be parsed (scored WRONG)"
        )
    if pending:
        problems.append(
            f"{pending} answers have no judgment yet (run the judge stage)"
        )
    expected = len(retrieval) * len(cuts)
    answered = sum(
        1 for r in retrieval for c in cuts if f"{r['qid']}@{c}" in ans_rows
    )
    if answered < expected:
        problems.append(
            f"only {answered} of {expected} answers generated (run the answer "
            "stage)"
        )
    expected_q = sum(
        1
        for idx in selected(data, args)
        for qa in data[idx]["qa"]
        if int(qa.get("category", 0)) != 5 or args.include_adversarial
    )
    if args.limit == 0 and len(retrieval) < expected_q:
        problems.append(
            f"only {len(retrieval)} of {expected_q} questions retrieved"
        )

    print("\n" + "=" * 64)
    print(
        f"RUN {args.run_id}   answer model: {args.answer_model}   judge "
        f"model: {args.judge_model}"
    )
    if args.judge_style == "strict":
        judge_desc = "STRICT (written for this project, not Mem0's)"
    else:
        judge_desc = (
            "lenient ("
            + ("Mem0 judge prompt, verbatim" if mem0 else "own simple prompt")
            + ")"
        )
    print(f"judge prompt: {judge_desc}")
    print(
        "OpenAI reasoning effort (this stage's setting, empty = model "
        f"default): {args.reasoning_effort or 'default'}"
    )
    structured = (
        " + structured answers (JSON reasoning/answer, NOT Mem0 protocol)"
        if args.structured_answers
        else ""
    )
    print(
        f"prompt style: {args.prompt_style}{structured}   "
        f"cutoffs: {args.cutoffs}   retrieved top_k: {args.top_k}"
    )
    for c in cuts:
        by_cat = per_cutoff[c]
        print(f"\n--- top {c} memories ---")
        print(
            f"{'category':<22}{'n':>6}{'judge acc':>12}{'F1':>8}"
            f"{'ans in ctx':>12}"
        )
        tot = {"n": 0, "correct": 0, "f1": 0.0, "in_ctx": 0}
        for cat in sorted(by_cat):
            cc = by_cat[cat]
            name = f"{cat} {CATEGORY_NAMES.get(cat, '?')}"
            print(
                f"{name:<22}{cc['n']:>6}"
                f"{100 * cc['correct'] / cc['n']:>11.1f}%"
                f"{100 * cc['f1'] / cc['n']:>7.1f}"
                f"{100 * cc['in_ctx'] / cc['n']:>11.1f}%"
            )
            if cat != 5:
                for k in tot:
                    tot[k] += cc[k]
        if tot["n"]:
            print(
                f"{'overall (cats 1-4)':<22}{tot['n']:>6}"
                f"{100 * tot['correct'] / tot['n']:>11.1f}%"
                f"{100 * tot['f1'] / tot['n']:>7.1f}"
                f"{100 * tot['in_ctx'] / tot['n']:>11.1f}%"
            )
    if args.judge_style == "strict":
        print(
            "\njudge acc  = share graded CORRECT by the judge model, using "
            "this project's STRICT judge prompt (all gold items required, no "
            "partial credit)"
        )
    elif mem0:
        print(
            "\njudge acc  = share graded CORRECT by the judge model, using "
            "Mem0's judge prompt copied verbatim"
        )
    else:
        print(
            "\njudge acc  = share graded CORRECT by the judge model, using "
            "this script's own judge prompt"
        )
    print("F1         = simplified token F1 (no stemming)")
    print(
        "ans in ctx = every gold-answer token appears in the retrieved "
        "memories (a retrieval check; it is NOT the same metric as a 'context "
        "hit rate' from other tools)"
    )
    print(f"\nINTEGRITY: {'VALID' if not problems else 'INVALID'}")
    for p in problems:
        print(f"  - {p}")
    if not problems:
        print(
            "  no ingest failures, no degraded searches, server counters clean"
        )
    print(
        "\nrecord with the result:",
        manifest.get("version_label") or "(no --version-label given)",
        "| ollama:",
        manifest.get("ollama_models", "unknown"),
    )
    print("=" * 64)
    write_json(
        out / "summary.json",
        {
            "problems": problems,
            "prompt_style": args.prompt_style,
            "structured_answers": args.structured_answers,
            "cutoffs": cuts,
            "by_cutoff": {
                str(c): {str(k): v for k, v in per_cutoff[c].items()}
                for c in cuts
            },
            "manifest": manifest,
        },
    )


def cmd_models(args):
    r = requests.get(
        args.openai_base_url + "/v1/models",
        headers=openai_headers(),
        timeout=60,
    )
    if r.status_code == 401:
        raise SystemExit(
            "OpenAI rejected the key (401). Check: the key was set in THIS "
            "CMD window "
            "(set OPENAI_API_KEY=sk-... with no quotes), it is the full key, "
            "it is not revoked, "
            "and the project it belongs to has billing enabled. Server said: "
            + r.text[:200]
        )
    r.raise_for_status()
    for m in sorted(x["id"] for x in r.json()["data"]):
        print(m)


# Settings used only when this file is run with no arguments (for example
# with the Play button in VS Code). With arguments
# (python benchmark.py all --conv 0 ...) they are ignored.
# PLAY_KEY: the ChatSorter benchmark key, or empty to be asked each time.
PLAY_KEY = ""
PLAY_MODEL = "hf.co/unsloth/gemma-3-12b-it-GGUF:UD-Q3_K_XL"
PLAY_ARGS = [
    "all",
    "--data",
    "locomo10.json",
    "--all",
    "--run-id",
    "gemma_all_r1",
    "--chatsorter-url",
    "https://api.chatsorter.com",
    "--backend",
    "ollama",
    "--answer-model",
    PLAY_MODEL,
    "--judge-model",
    PLAY_MODEL,
    "--cutoffs",
    "50",
    "--version-label",
    "api_4 + audit fixes",
    "--note",
    "hosted API, gemma-3-12b-it UD-Q3_K_XL answer+judge",
]


def apply_play_settings():
    if len(sys.argv) > 1:
        return
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    sys.argv += PLAY_ARGS
    if not os.environ.get("CHATSORTER_API_KEY"):
        key = PLAY_KEY.strip()
        if not key:
            import getpass

            key = getpass.getpass(
                "Paste the ChatSorter benchmark key, then press Enter: "
            ).strip()
        os.environ["CHATSORTER_API_KEY"] = key


def run_pipelined(args, data, cs, out):
    """Conversation N is answered and judged (local model) while conversation
    N+1 is already being ingested and searched on the ChatSorter server. Same
    results as running them one after another.
    """
    import queue
    import threading

    convs = selected(data, args)
    ready = queue.Queue()
    failure = []

    def producer():
        try:
            for idx in convs:
                stage_ingest(args, data, cs, out, [idx])
                stage_retrieve(args, data, cs, out, [idx])
                ready.put(idx)
        except (
            BaseException
        ) as e:  # SystemExit from a failed ingest must reach the main thread
            failure.append(e)
        finally:
            ready.put(None)

    worker = threading.Thread(target=producer, daemon=True)
    worker.start()
    while True:
        idx = ready.get()
        if idx is None:
            break
        log(
            f"conv {idx}: ingest and search done; answering and judging now "
            f"(the next conversation keeps ingesting in the background)"
        )
        stage_answer(args, data, out, idx)
        stage_judge(args, data, out, idx)
    worker.join()
    if failure:
        raise failure[0]


def main():
    apply_play_settings()
    p = argparse.ArgumentParser(
        description="LoCoMo benchmark harness for ChatSorter"
    )
    p.add_argument(
        "stage",
        choices=[
            "ingest",
            "retrieve",
            "answer",
            "judge",
            "report",
            "all",
            "models",
        ],
    )
    p.add_argument("--data", default="locomo10.json")
    p.add_argument("--run-id", default="run1")
    p.add_argument("--out", default="")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument(
        "--conv",
        default="",
        help="comma-separated conversation indexes (default: 0 only)",
    )
    sel.add_argument("--all", action="store_true", help="all conversations")
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="stop retrieval after N questions per conversation (0 = all)",
    )
    p.add_argument(
        "--include-adversarial",
        action="store_true",
        help="include category 5 (excluded by default)",
    )
    p.add_argument(
        "--include-captions",
        action="store_true",
        help=(
            "append image captions (already the default with --prompt-style "
            "mem0)"
        ),
    )
    p.add_argument(
        "--no-as-of",
        action="store_true",
        help=(
            "do not send as_of with searches (labels like 'date has passed' "
            "then use today's real date)"
        ),
    )
    p.add_argument(
        "--no-captions",
        action="store_true",
        help="with --prompt-style mem0: do not append image captions",
    )
    p.add_argument(
        "--all-user-role",
        action="store_true",
        help="send every turn as role=user instead of A=user, B=assistant",
    )
    p.add_argument(
        "--prompt-style",
        choices=["mem0", "own"],
        default="mem0",
        help=(
            "mem0 = Mem0 benchmark prompts, roles, captions, cutoffs "
            "(default); own = this script's simple prompts"
        ),
    )
    p.add_argument(
        "--structured-answers",
        action="store_true",
        help=(
            "force the answering model to reply as JSON {reasoning, answer}; "
            "stored as the reasoning plus a line 'ANSWER: <answer>'. A "
            "deviation from Mem0's runner, recorded in the manifest. Answers "
            "and judgments are kept in separate files, so an earlier run is "
            "never overwritten"
        ),
    )
    p.add_argument(
        "--retry-wait",
        type=float,
        default=20.0,
        help=(
            "seconds to wait before retrying a failed search (doubles each "
            "retry)"
        ),
    )
    p.add_argument(
        "--no-pipeline",
        action="store_true",
        help=(
            "with stage all and several conversations: run the stages one "
            "after another instead of overlapping them"
        ),
    )
    p.add_argument(
        "--cutoffs",
        default=None,
        help=(
            "comma-separated memory counts to score (mem0 default 10,20,50; "
            "own default = --top-k)"
        ),
    )
    p.add_argument("--chatsorter-url", default="http://localhost:5050")
    p.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="memories to retrieve (default 50 for mem0 style, 10 for own)",
    )
    p.add_argument("--messages-per-summary", type=int, default=5)
    p.add_argument("--ingest-timeout", type=int, default=6 * 3600)
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--backend",
        choices=["ollama", "openai", "openai-batch"],
        default="ollama",
    )
    p.add_argument("--answer-model", default="gemma3:12b")
    p.add_argument("--judge-model", default="gemma3:12b")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--openai-base-url", default="https://api.openai.com")
    p.add_argument(
        "--max-output-tokens",
        type=int,
        default=0,
        help="0 = sensible default (ollama) or no cap (OpenAI)",
    )
    p.add_argument(
        "--judge-style",
        choices=["lenient", "strict"],
        default="lenient",
        help=(
            "lenient = the prompt of --prompt-style (Mem0's by default); "
            "strict = this script's hard-to-pass judge prompt. Judgments are "
            "stored separately, so both can be run on the same answers"
        ),
    )
    p.add_argument(
        "--reasoning-effort",
        default="",
        help=(
            "OpenAI reasoning models only: low, medium, high ... (empty = the "
            "model's own default, which is medium for gpt-6 models). Applies "
            "to whichever stage you run; it is printed in the report header "
            "so it is disclosed"
        ),
    )
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--yes",
        action="store_true",
        help="confirm that OpenAI calls may spend money",
    )
    p.add_argument(
        "--collect",
        action="store_true",
        help="fetch finished OpenAI batch results",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help=(
            "openai-batch: send this many requests per batch, one batch at a "
            "time, saving each as it finishes (0 = one big batch)"
        ),
    )
    p.add_argument(
        "--import-batch",
        default="",
        help=(
            "path to a downloaded batch output .jsonl whose results should be "
            "saved first, so they are not paid for again"
        ),
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help=(
            "with --batch-size: submit all the batches and return; run the "
            "same command again later to collect and to submit what is left"
        ),
    )
    p.add_argument(
        "--batch-retries",
        type=int,
        default=20,
        help="with --batch-size: tries per batch when OpenAI refuses it",
    )
    p.add_argument(
        "--batch-retry-wait",
        type=float,
        default=120.0,
        help=(
            "with --batch-size: seconds to wait before trying a refused batch "
            "again"
        ),
    )
    p.add_argument(
        "--wait",
        action="store_true",
        help="with --collect, keep polling until the batch ends",
    )
    p.add_argument(
        "--version-label",
        default="",
        help="zip name or git commit of the ChatSorter code under test",
    )
    p.add_argument(
        "--note",
        default="",
        help="free text, e.g. CS_SUPERSESSION value, CS_MAX_EMBED, models",
    )
    args = p.parse_args()
    mem0 = args.prompt_style == "mem0"
    if args.top_k is None:
        args.top_k = 50 if mem0 else 10
    if args.cutoffs is None:
        args.cutoffs = "10,20,50" if mem0 else str(args.top_k)
    if max(cutoffs_of(args)) > args.top_k:
        raise SystemExit(
            f"--cutoffs {args.cutoffs} is deeper than --top-k {args.top_k}"
        )
    args.captions = (mem0 and not args.no_captions) or args.include_captions
    args.mem0_roles = mem0 and not args.all_user_role

    if args.stage == "models":
        return cmd_models(args)

    data = load_conversations(args.data)
    out = Path(args.out or f"results_{args.run_id}")
    out.mkdir(parents=True, exist_ok=True)

    key = os.environ.get("CHATSORTER_API_KEY", "")
    cs = ChatSorter(args.chatsorter_url, key) if key else None
    if args.stage in ("ingest", "retrieve", "all") and cs is None:
        raise SystemExit(
            "Set CHATSORTER_API_KEY in your environment (a paid-plan key)."
        )
    if args.stage == "report" and cs is None:
        cs = ChatSorter(args.chatsorter_url, "unused")  # /health needs no key

    stages = (
        ["ingest", "retrieve", "answer", "judge", "report"]
        if args.stage == "all"
        else [args.stage]
    )
    if args.stage == "all" and args.backend != "ollama":
        raise SystemExit(
            "'all' is for the local backend. Use the separate stages for "
            "OpenAI."
        )
    if (
        args.stage == "all"
        and len(selected(data, args)) > 1
        and not args.no_pipeline
    ):
        log(
            "=== ingest + search + answer + judge (pipelined: next "
            "conversation ingests while this one is answered) ==="
        )
        run_pipelined(args, data, cs, out)
        log("=== report ===")
        stage_report(args, data, cs, out)
        return
    for st in stages:
        log(f"=== {st} ===")
        if st == "ingest":
            stage_ingest(args, data, cs, out)
        elif st == "retrieve":
            stage_retrieve(args, data, cs, out)
        elif st == "answer":
            stage_answer(args, data, out)
        elif st == "judge":
            stage_judge(args, data, out)
        elif st == "report":
            stage_report(args, data, cs, out)


if __name__ == "__main__":
    main()
