"""Replay first-round policy only on archived Actions ZIPs, without using ground-truth labels."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from science_image.checkpoints import digest
from science_image.purification import evidence_graph, feedback_controller, grounding
from science_image.purification.evidence_schema import boxes_for


def snapshots(archives):
    seen = set()
    for path in archives:
        with ZipFile(path) as archive:
            for file in archive.namelist():
                if not file.endswith("/purification_round_0.json"):
                    continue
                folder = Path(file).parent
                docs = {}
                for member in archive.namelist():
                    if (Path(member).parent != folder or not member.endswith(".json")
                            or not (Path(member).stem.startswith("agent_")
                                    or Path(member).stem in ("generation_trace", "purification_round_0"))):
                        continue
                    doc = json.loads(archive.read(member))
                    checksum = doc.pop("_sha256")
                    if digest(doc) != checksum or doc["_name"] != Path(member).stem or checksum in docs:
                        raise ValueError(f"Invalid checkpoint {member}")
                    docs[checksum] = doc
                rounds = [d for d in docs.values() if d["_name"] == "purification_round_0"]
                if len(rounds) != 1:
                    raise ValueError(f"Ambiguous checkpoint {file}")
                first = rounds[0]
                sha = first["image_sha256"]
                if sha in seen:
                    raise ValueError("Duplicate image. Use a single attempt per shard.")
                seen.add(sha)
                active, cursor = [], first["_parent"]
                while cursor in docs:
                    d = docs.pop(cursor)
                    if d["image_sha256"] != sha:
                        raise ValueError("Mixed image chain")
                    if d["_name"].startswith("agent_"):
                        active.append(d)
                    cursor = d["_parent"]
                if not active or cursor != folder.name:
                    raise ValueError(f"Incomplete checkpoint chain {folder}")
                yield folder.parent.name, active[::-1], first


def replay(agents, first):
    info, boxes, entries, decisions, log = {}, {}, [], {}, {}
    for agent in agents:
        info.update(agent["measurements"])
        boxes.update(agent["boxes_xyxy"])
        entries.extend(agent["candidates"])
    size = boxes["ALL"][0][2:]
    views = SimpleNamespace(boxes=boxes, image=SimpleNamespace(size=size))
    facts = {k: f for record in first["measurements"] for k, f in record["facts"].items()}
    if set(first["history"]) != {e["id"] for e in entries}:
        raise ValueError("Candidate IDs disagree with the first review")
    for item in entries:
        key = item["id"]
        item.update(boxes_xyxy=boxes_for(item, views), original_size=size)
        h = first["history"][key]
        review, decisions[key] = grounding.evaluate(
            item, h["reading"], h.get("raw_review", h["review"]), [], facts,
            grounding.location_check(item, info)
        )
        log[key] = [dict(review=review, reading=h["reading"], after_graph=decisions[key])]
    edges = set()
    evidence_graph.connect(entries, log, edges, enhanced=True)
    evidence_graph.resolve(decisions, edges)
    grounding.finalize(decisions)
    next_ids = [k for k in feedback_controller.plan(decisions) if not grounding.stop_reason(log[k], decisions[k])]
    return decisions, next_ids


def compare(archives):
    stats, flags = Counter(), defaultdict(list)
    for name, agents, first in snapshots(archives):
        after, pending = replay(agents, first)
        before = first["decisions"]
        stats.update(images=1, observations=len(before), original_pending=len(first["feedback"]),
                     replay_pending=len(pending))
        for label, rows in (("original", before), ("replay", after)):
            stats[label+"_source_votes"] += sum(
                d["status"] == "keep" and d.get("direction", "neutral") != "neutral" for d in rows.values()
            )
            stats[label+"_outside_flags"] += sum("location" in d["issues"] for d in rows.values())
        for k, d in after.items():
            if "location" in d["issues"]:
                flags[name].append(dict(id=k, check=d["location_check"],
                                        previous_reward=before[k]["reward"], source_reward=d["reward"]))
    if not stats["images"]:
        raise ValueError("No first-round checkpoints found")
    return dict(scope="first_round_policy_only", counts=stats, outside_only=flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    print(json.dumps(compare(parser.parse_args().archives), indent=2, ensure_ascii=False))
