"""多角色取证、逐条复核和来源裁决。支持可选的零样本证据自净化。"""

import time
from copy import copy

from core.common import try_parse_json_strict
from .evidence import batches, collect, pack, statistics
from .model import OutputLimitError
from .recovery import DEFAULTS, InvalidReply
from . import policy as inspection
from .paper import PAPER_CONTEXT, PAPER_ROLES
from .prompts import (AE_REVIEW, AEGIS_CONTEXT, BASE, BINARY, DIRECT, DIRECTIONS, REVIEW, ROLES, TRACE_REVIEW, TRACE_VERDICT,
                      VERDICT, VERDICTS, expert_prompt)
from .views import REGIONS, measure_text_edges, measure_whitespace

def field(item, name, choices=None):
    value = item.get(name) if isinstance(item, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空文本。")
    value = value.strip()
    if choices is not None and value not in choices:
        raise ValueError(f"{name} 只能用 {list(choices)}。")
    return value


def rows(data, key):
    if not isinstance(data, dict) or not isinstance(data.get(key), list):
        raise ValueError(f"回复必须是对象，其中 {key} 必须是数组。")
    return data[key]


def observation(data, regions):
    items = rows(data, "observations")
    checked = field(data, "checked")
    evidence = [{"region": field(e, "region", regions), "location": field(e, "location"),
             "finding": field(e, "finding"), "direction": field(e, "direction", DIRECTIONS),
             "alternative": field(e, "alternative")} for e in items]
    for raw, entry in zip(items, evidence, strict=True):
        anchor = raw.get("anchor")
        if isinstance(anchor, str) and 0 < len(anchor.strip()) <= 120:
            entry["anchor"] = anchor.strip()
        box = raw.get("box1000")
        if box is not None:
            if not (isinstance(box, list) and len(box) == 4
                    and all(type(v) is int and 0 <= v <= 1000 for v in box)
                    and box[0] < box[2] and box[1] < box[3]):
                raise ValueError("box1000 需为整图千分坐标 [左,上,右,下] 或 null。")
            entry["box1000"] = box
    return checked, evidence


def recover_observations(data, regions):
    """第二次仍有无效条目时保留所有有效条目，并记录跳过的位置。"""
    if not isinstance(data, dict) or not isinstance(data.get("observations"), list):
        return None
    checked = data.get("checked")
    if not isinstance(checked, str) or not checked.strip():
        return None
    valid = []
    skipped = []
    for index, item in enumerate(data["observations"], 1):
        try:
            _, evidence = observation({"checked": checked, "observations": [item]}, regions)
        except ValueError as exc:
            skipped.append(f"第 {index} 条：{exc}")
        else:
            valid.extend(evidence)
    if valid and skipped:
        return (checked.strip(), valid), "跳过无效观察：" + " ".join(skipped)
    return None


def measured_observation(data, regions):
    checked, evidence = observation(data, regions)
    if checked.strip() in {"核对范围", "已查内容", "检查范围"}:
        raise ValueError("请报告实际核对的对象，不能复制占位词。")
    return checked, evidence


def recover_measured(data, regions):
    # An invalid expert reply cannot erase independently extracted measurements.
    # Network errors still propagate and the last valid checkpoint is retained.
    if isinstance(data, dict) and isinstance(data.get("observations"), list):
        # Salvage only content which passed the existing item validator.
        # The diagnostic marker is never an observation or a source vote.
        try:
            measured_observation(dict(data, observations=[]), regions)
        except ValueError:
            marker = "检查摘要无效，待复核"
            marked = dict(data, checked=marker)
            note = "检查摘要无效，不能据此推断该角色已完成核查。"
            try:
                checked, valid = observation(marked, regions)
            except ValueError:
                partial = recover_observations(marked, regions)
                if partial is None:
                    return None
                (checked, valid), skipped = partial
                note += skipped
            return (checked, valid), note
        return recover_observations(data, regions)
    return None


def review(data, ids):
    checked = []
    for row in rows(data, "reviews"):
        checked.append({"id": field(row, "id", ids), "status": field(row, "status", ("keep","drop","unsure")),
                        "direction": field(row, "direction", DIRECTIONS), "reason": field(row, "reason")})
    if sorted(r["id"] for r in checked) != sorted(ids):
        raise ValueError(f"必须恰好复核这些 ID 各一次：{ids}。")
    return checked


def decision(data, eligible):
    ids = rows(data, "evidence_ids")
    if any(not isinstance(i, str) or i not in eligible for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"evidence_ids 只能引用已保留 ID，各一次：{list(eligible)}。")
    label = field(data, "label", VERDICTS)
    explanation = field(data, "explanation")
    if label != "uncertain" and not any(eligible[i] == label for i in ids):
        return {"label": "uncertain", "evidence_ids": [],
                "explanation": "裁决所引证据缺少与该来源方向一致的复核结果，现有证据不足。"}
    return {"label": label, "evidence_ids": ids, "explanation": explanation}


def run(views, model, progress=lambda message: None, mode="agents", binary=False, *,
        encoding_tools=False, encoding_ocr="tesseract", pp_table=False,
        connections_tools=False, connections_ocr="tesseract",
        notation_tools=False, notation_ocr="tesseract", pp_formula=False,
        panels_tools=False, panels_ocr="tesseract", trace_tools=False, aeroblade=None,
        purify=False, feedback_rounds=2, decision_options=None, checkpoint=None, policy="legacy",
        main_agent=False, main_catalog=None, v8_arm=None, v9_arm=None):
    start = time.monotonic()
    attempts = checkpoint.attempts if checkpoint else {}
    candidates = []
    trace_ids = set()
    inspections = {}
    format_notes = checkpoint.notes if checkpoint else {}
    purification = None
    decision_log = None
    resolver = None
    if decision_options is not None:
        from .decision import DecisionOptions
        from .decision.conflict_resolver import ConflictResolver
        if not isinstance(decision_options, DecisionOptions):
            raise ValueError("decision_options 需要 DecisionOptions 实例。")
        resolver = ConflictResolver(decision_options)
        purify = True
    if type(feedback_rounds) is not int or not 0 <= feedback_rounds <= 2:
        raise ValueError("feedback_rounds 只能取 0、1 或 2。")
    paper = views.profile == "paper"
    four = policy == "render_four"
    evidence_mode = decision_options is not None and decision_options.render_judge == "evidence"
    if evidence_mode and (not four or decision_options.scope != "binary"):
        raise ValueError("证据裁决仅支持 render_four 二分类。")
    if v9_arm is not None:
        from .decision import v9
        if (v9_arm not in v9.ARMS or v8_arm is not None or not four or not binary or not resolver
                or evidence_mode or main_agent or mode != "agents"):
            raise ValueError("不匹配的 V9 配置")
        purify = False  # V9 replaces the blanket V8 purifier with targeted trials.
    if v8_arm is not None:
        from .decision import v8
        if (v8_arm not in v8.ARMS or not four or not binary or not resolver or evidence_mode
                or main_agent != (v8_arm != "8.0") or mode != "agents"):
            raise ValueError("不匹配的 V8 配置")
        purify = v8_arm == "8.3"
    if main_agent and not four:
        raise ValueError("主调查员仅用于 render_four。")
    tool_first = policy == "tool_first" or four
    if tool_first:
        from . import probes
        encoding_tools = connections_tools = notation_tools = panels_tools = trace_tools = True
    trace_tools = trace_tools or aeroblade is not None
    system = BASE + (PAPER_CONTEXT if paper else "")
    if resolver and decision_options.scope == "aegis":
        system = BASE + AEGIS_CONTEXT

    adapter = getattr(model, "encoding_lora", None)
    use_tools = bool(encoding_tools or adapter or pp_table or encoding_ocr != "tesseract")
    connections_adapter = getattr(model, "connections_lora", None)
    use_links = bool(connections_tools or connections_adapter or connections_ocr != "tesseract")
    notation_adapter = getattr(model, "notation_lora", None)
    use_notes = bool(notation_tools or notation_adapter or notation_ocr != "tesseract" or pp_formula)
    panels_adapter = getattr(model, "panels_lora", None)
    use_panels = bool(panels_tools or panels_adapter or panels_ocr != "tesseract")
    grounded = policy != "legacy"
    if policy not in inspection.POLICIES or (grounded and decision_options is None):
        raise ValueError("新策略需要增强裁决。")
    if grounded and any((adapter, connections_adapter, notation_adapter, panels_adapter)):
        raise ValueError("零样本策略不使用外部角色适配器。")
    if (use_tools or use_links or use_notes or use_panels or trace_tools or purify) and (not paper or mode != "agents"):
        raise ValueError("论文插图工具、自净化和专属 LoRA 仅用于 paper + agents。")
    if trace_tools or purify or checkpoint:
        # A caller can reuse the same image for a paired run with the branch disabled.
        views = copy(views)
        views.boxes = views.boxes.copy()
        views.info = dict(views.info, boxes_xyxy=views.boxes)
        for key in ("encoding", "connections", "notation", "panels", "rendering", "generation_trace"):
            views.info.pop(key, None)

    def ask(stage, prompt, images, validate, recover=None, *, adapter_role=None, limit=None, system_override=None):
        """仅在回复格式错误时重试一次；连接失败直接报错，避免生成假报告。"""
        if four:
            order = {str(i): im.info["crop_order"] for i, im in enumerate(images, 1) if "crop_order" in im.info}
            if order:
                prompt = prompt.replace("程序添加编号的局部图", "无标题的局部图").replace(
                    "只读取编号下方的原始局部，编号和白色画布由程序添加。", "只读取原始局部，画布留白由程序添加。")
                prompt += ("\n各图内的裁剪顺序，按每行最多两格，从左至右、从上至下。"
                           "这些索引仅供对应，禁止作为图中文字或证据。" + pack(order))
        if limit is None:
            limit = 1024 if stage.endswith("规划") else 2048
        if four and limit==2048:
            limit=4096
        kwargs = {"max_tokens": limit} if getattr(model, "accepts_token_limit", False) is True else {}
        if checkpoint:
            key = checkpoint.request_key(stage, prompt, images, adapter_role, limit)
            cached = checkpoint.cached(key)
            if cached:
                progress("恢复已验证的回复 · " + stage)
                attempts[stage] = cached["attempts"]
                if cached["note"]:
                    format_notes[stage] = cached["note"]
                return cached["result"]
        progress(stage)
        feedback = ""
        for attempt in (1, 2):
            attempts[stage] = attempt
            query = model.ask
            if adapter_role == "encoding" and adapter:
                query = model.ask_encoding
            if adapter_role == "connections" and connections_adapter:
                query = model.ask_connections
            if adapter_role == "notation" and notation_adapter:
                query = model.ask_notation
            if adapter_role == "panels" and panels_adapter:
                query = model.ask_panels
            parsed = answer = None
            try:
                answer = query(system_override or system, prompt + feedback, images, **kwargs)
                parsed = try_parse_json_strict(answer)
                result = validate(parsed)
            except ValueError as exc:
                if four and answer is None and not isinstance(exc, OutputLimitError):
                    raise
                if four and checkpoint:
                    checkpoint.rejected(key, stage, attempt, str(exc), getattr(exc, "partial", None) or answer)
                if isinstance(exc, OutputLimitError):
                    format_notes[stage] = str(exc)
                feedback = f"\n上一次格式检查失败：{exc} 请重新查看图片并完整返回上述格式。"
                if four and isinstance(exc, OutputLimitError):
                    feedback += "每项最多一句话。取证阶段每页最多两条观察，剩余用 has_more=true。"
                    if kwargs:
                        kwargs["max_tokens"] = min(8192, 2*limit)
                if attempt == 1:
                    continue
                try:
                    recovered = recover(parsed) if recover and parsed is not None else None
                except ValueError:
                    if not four:
                        raise
                    recovered = None
                if four and recovered is None:
                    note = f"两次格式校验失败，缺失本项模型输出。{exc}"
                    format_notes[stage] = note
                    if stage in DEFAULTS:
                        recovered = validate(DEFAULTS[stage]), note
                    elif any(stage == spec[0] or stage.startswith(spec[0]+" 第") for spec in render_four.ROLES.values()):
                        recovered = ("取证回复格式无效，本页缺失，保留已取得的观察和工具读数。", [], False), note
                    else:
                        raise InvalidReply(f"{stage} {note}") from exc
                if recovered is None:
                    raise ValueError(f"{stage} 连续两次回复不符合格式：{exc}") from exc
                result, format_notes[stage] = recovered
            if checkpoint:
                checkpoint.accepted(key, stage, result)
            return result

    def report(verdict, reviews):
        if evidence_mode and (verdict.get("label") not in ("real", "ai_generated")
                              or not verdict.get("evidence_ids") or not decision_log
                              or "evidence_judge" not in decision_log):
            raise InvalidReply("缺少有效证据裁决，禁止进入直接二选一。")
        if checkpoint:
            checkpoint.commit("decision", verdict=verdict, reviews=reviews, decision=decision_log)
        comparison = None
        if binary:
            if verdict["label"] != "uncertain":
                label = "ai_generated" if verdict["label"] == "partial_ai" else verdict["label"]
                comparison = {"label": label, "explanation": verdict["explanation"], "basis": "primary"}
            else:
                retained = {r["id"]: r for r in reviews if r["status"] == "keep" and r["id"] not in trace_ids}
                if decision_log is not None:
                    retained = {i: retained[i] for i in decision_log["eligible_ids"] if i in retained
                                and (not four or decision_log["assessments"][i].get("vote"))}
                support = [{"finding": e["finding"], "review": retained[e["id"]]["reason"],
                            "alternative": e["alternative"]} for e in candidates if e["id"] in retained]
                def read_choice(obj):
                    return {"label": field(obj, "label", ("real", "ai_generated")),
                            "explanation": field(obj, "explanation"), "basis": "forced_after_abstention"}
                if four:
                    panel = decision_log["instruments"]
                    comparison = instruments.binary_choice(panel, decision_log["blocking"])
                    if comparison and "adaptive" in decision_log:
                        comparison["basis"] = "measurement_screen"
                        comparison["explanation"] += " 局部意见与总体测量分开记录，仅供强制二分类对照。"
                    context = [r for r in panel["records"] if r["reason"] not in ("excluded","contested","explained","duplicate","contradicted","supplement_unstable")]
                    support = dict(verified=support, measurements=context,
                                   limits="只比较可核查的事实。测量不等于来源。不要根据研究主题、排版规范或图中出现大模型推断来源。")
                if comparison is None:
                    comparison = ask("实验二选一", BINARY + pack(support), [views.overview], read_choice)
                    if four:
                        comparison.update(presented_ids=[r["id"] for r in context],
                                          basis="context_after_abstention" if context else "forced_after_abstention")
        result = {"schema_version": 2, "profile": views.profile, "binary_comparison": comparison, "model": model.model, "backend": model.backend, "mode": mode,
                "image": views.info, "inspections": inspections, "format_notes": format_notes, "candidates": candidates,
                "reviews": reviews, "verdict": verdict, "calls": sum(attempts.values()),
                "attempts": attempts, "seconds": round(time.monotonic() - start, 2)}

        if mode == "agents":
            result["evidence_stats"] = statistics(inspections, candidates, reviews, verdict)
        if purification is not None:
            result["purification"] = purification
        if decision_log is not None:
            result["decision"] = decision_log
        if four:
            result["format_degraded"] = bool(format_notes)
            result["policy"] = policy
            result["skill_version"] = render_four.SKILL_VERSION
            if main_agent:
                routing = views.info["routing"]
                routing["calls"] = sum(attempts.get(step["stage"], 0) for step in routing["steps"])
            result["agent_names"] = {role: spec[0] for role, spec in roles.items()}
        if checkpoint:
            checkpoint.complete(result)
        return result

    if mode == "direct":
        def read_direct(data):
            return {"label": field(data, "label", VERDICTS), "evidence_ids": [],
                    "explanation": field(data, "explanation")}
        return report(ask("单次直接判断", DIRECT, [views.overview], read_direct), [])
    if mode != "agents":
        raise ValueError("mode 需为 agents 或 direct。")

    roles = PAPER_ROLES if paper else ROLES
    requested = dict(encoding=use_tools, connections=use_links, notation=use_notes, panels=use_panels)
    if four:
        from . import rendering, render_four, instruments
        roles = render_four.ROLES
        views.info["routing"] = dict(roles=list(roles), reason="固定执行四个取证角色")
        saved = checkpoint.restore("rendering") if checkpoint else None
        if saved:
            progress("恢复原图渲染测量")
            views.info["rendering"] = saved["data"]
        else:
            progress("原图重复图形、边缘波动及四种扰动对照")
            views.info["rendering"] = rendering.measure(views.image)
            if checkpoint:
                checkpoint.commit("rendering", data=views.info["rendering"])
    if tool_first:
        saved = checkpoint.restore("pixel_probes") if checkpoint else None
        if saved is None:
            progress("主动测量分组柱、图例、节点、箭头、背景和重复字形")
            saved = probes.preflight(views.image, notation_ocr, pp_formula, all_matches=four)
            if checkpoint:
                checkpoint.commit("pixel_probes", **saved)
        probe, edges_pre, notes_pre = saved["probes"], saved["text_edges"], saved["notation"]
        views.info.update(probes=probe, text_edge_measurement=edges_pre)
    if v8_arm == "8.0" or v9_arm is not None:
        for role in roles:
            seeds = list(probes.leads(probe, role, all_matches=True))
            if role == "notation":
                seeds.extend(render_four.extra(views, role, [])[1])
            instruments.annotate(seeds, views.info)
            for e in seeds:
                candidates.append({"id": f"E{len(candidates)+1}", "role": role, **e})
            inspections[role] = {"status": "tools_only"}
        if v9_arm is not None:
            verdict, decision_log = v9.run(views, candidates, v9_arm, ask, checkpoint)
            if verdict["label"] not in ("real","ai_generated") or not verdict["evidence_ids"]:
                raise InvalidReply("V9 缺少证据，禁止直接二选一")
            inspections.clear()
            for item in decision_log["investigation"]["reports"]:
                inspections[item["role"]] = item["review"]
            result = report(verdict, [])
            result["agent_names"] = v9.ROLES if v9_arm != "9.0" else {}
            result["skill_version"] = decision_log["policy"]
            return result
        verdict, decision_log = v8.fuse(views.image, candidates)
        return report(verdict, [])
    if policy in ("adaptive", "tool_first"):
        route = ask("图类调度", inspection.ROUTE, [views.overview], inspection.route, limit=320)
        if tool_first:
            route = probes.route(route, probe)
        views.info["routing"] = route
        for role in roles:
            if role not in route["roles"]:
                inspections[role] = {"status": "skipped", "reason": route["reason"]}
        roles = {role: roles[role] for role in route["roles"]}
    make_prompt = inspection.prompt if grounded else expert_prompt
    if four:
        make_prompt = render_four.prompt
    def measure_once(key, compute):
        if not (main_agent and checkpoint):
            return compute()
        stage = "investigator_measure_" + key
        saved = checkpoint.restore(stage)
        if saved:
            return saved["data"]
        data = compute()
        checkpoint.commit(stage, data=data)
        return data

    def prepare_trace(role):
        if four and role == "generation_trace":
            saved = checkpoint.restore("generation_trace") if checkpoint else None
            if saved:
                views.info[role] = saved["trace"]
            else:
                progress("局部噪声、频域、平坦区颜色和移位复测")
                views.info[role] = render_four.measure_trace(views.image, views.info, aeroblade)
                if checkpoint:
                    checkpoint.commit("generation_trace", trace=views.info[role])

    def prepare_expert(role):
        name, task, extra = roles[role]
        regions = list(REGIONS)
        images = [views.overview]
        if paper:
            additions = [f"Z{index+1}" for index in extra]
        else:
            additions = [extra] if extra in views.boxes else []
        if additions:
            regions.extend(additions)
            images.append(views.sheet([(role, region) for region in additions]))
        prompt = make_prompt(role, regions, task)
        use_encoding = role == "encoding" and use_tools
        if use_encoding:
            from . import encoding
            plan = ask("图表取证规划", encoding.PLANNER, [views.overview], encoding.plan, adapter_role="encoding")
            if tool_first:
                plan = probes.require(plan, "ocr", "axis", "geometry", "color", "consistency")
            measurements = measure_once("encoding", lambda: encoding.measure(views.image, plan, encoding_ocr, pp_table))
            measurements["adapter"] = adapter
            views.info["encoding"] = measurements
            if not four:
                prompt += encoding.evidence_prompt(measurements)
        if role == "connections" and use_links:
            from . import connections
            plan = ask("连接关系规划", connections.PLANNER, [views.overview],
                       connections.plan, adapter_role="connections")
            if tool_first:
                if plan["diagram"] == "other" and any(probes.facts(probe, role)):
                    plan = dict(plan, diagram="schematic", roi=[0, 0, 1000, 1000])
                if plan["diagram"] != "other":
                    plan = probes.require(plan, "topology")
            links = measure_once("connections", lambda: connections.measure(views.image, plan, connections_ocr))
            links["adapter"] = connections_adapter
            views.info["connections"] = links
            if "detail_xyxy" in links:
                views.boxes["CONNECT"] = [tuple(links["detail_xyxy"])]
                regions.append("CONNECT")
                images.append(views.sheet([("connections", "CONNECT")]))
            prompt = make_prompt(role, regions, task) + connections.evidence_prompt(links)
        if paper and (role == "panels" or (four and role == "encoding")):
            if use_panels:
                from . import panels
                plan = ask("面板与对应关系规划", panels.PLANNER, [views.overview],
                           panels.plan, adapter_role="panels")
                if tool_first and plan["kind"] != "other":
                    plan = probes.require(plan, "consistency")
                measurements = measure_once("panels", lambda: panels.measure(views.image, plan, panels_ocr))
                measurements["adapter"] = panels_adapter
                views.info["panels"] = measurements
                detail = []
                for key, boxes in measurements["details"].items():
                    views.boxes[key] = [tuple(b) for b in boxes]
                    regions.append(key)
                    detail.append(("panels", key))
                if detail:
                    images.append(views.sheet(detail))
                prompt = make_prompt(role, regions, task)
                if four:
                    prompt += encoding.evidence_prompt(views.info["encoding"])
                prompt += panels.evidence_prompt(measurements)
            layout = measure_whitespace(views.image)
            views.info["whitespace"] = layout
            prompt += "\n近白像素占比和近空网格面积占比（百分数）：" + pack(layout)
        if paper and role == "notation":
            if use_notes:
                from . import notation
                if tool_first and notes_pre["regions"]:
                    notes = notes_pre
                else:
                    plan = ask("文字与符号规划", notation.PLANNER, [views.overview],
                               notation.plan, adapter_role="notation")
                    if tool_first and plan["boxes"]:
                        plan = probes.require(plan, "glyph", "typography", "consistency")
                    notes = measure_once("notation", lambda: notation.measure(views.image, plan, notation_ocr, pp_formula, all_matches=four))
                notes["adapter"] = notation_adapter
                views.info["notation"] = notes
                detail = []
                for item in notes["regions"]:
                    key = item["id"]
                    views.boxes[key] = [tuple(item["box"])]
                    regions.append(key)
                    detail.append(("notation", key))
                if detail:
                    images.append(views.sheet(detail))
                prompt = make_prompt(role, regions, task) + notation.evidence_prompt(notes)
            measured = edges_pre if tool_first else (
                measure_text_edges(views.image, include_words=True) if grounded else measure_text_edges(views.image)
            )
            views.info["text_edge_measurement"] = measured

            edges = measured["edges"]
            sample = sorted(
                edges, key=lambda e: e["width_px"], reverse=True
            )[:6]

            summary = {
                "status": measured["status"],
                "threshold_px": measured["threshold_px"],
                "measured_count": len(edges),
                "warning_count": sum(e["warning"] for e in edges),
                "widest_edges": sample,
                "image_size": list(views.image.size),
            }
            prompt += (
                "\n原图测量，xy 为从左上角起算的像素坐标："
                + pack(summary)
            )
        if paper:
            prompt += " Z 表示从原图按位置取出的局部，编号只供定位。每条观察应指出能看清的具体对象。"
        if purify and not grounded:
            prompt += (" 每条可精确定位的观察另附 box1000，整图千分整数坐标 [左,上,右,下]。"
                       "跨区域或不确定时填 null。工具未覆盖的部分仅按可见事实记录。")
        seeds = list(inspection.measurement_leads(
            role, views.info.get(role, {}), views.image.size, all_matches=four
        )) if grounded else []
        if four:
            detail_prompt, extra_seeds = render_four.extra(views, role, images)
            prompt += detail_prompt
            seeds.extend(extra_seeds)
        if tool_first:
            seeds.extend(probes.leads(probe, role, all_matches=four))
            # Only bound the discovery prompt. Every seed below gets an ID and verification.
            if four:
                prompt += render_four.discovery_contract(role, seeds)
            else:
                prompt += (" checked 必须写实际看见的对象，未读清写具体限制，不能填空或复制占位词。"
                           "以下工具候选已有独立复查流程，禁止重复提交或推断其来源。仅补充其他独立现象。"
                           + pack([e["finding"] for e in seeds]))
        return prompt, images, regions, seeds

    if main_agent:
        from . import main_agent as investigator
        catalog = main_catalog or {}
        assignments = investigator.scheduler(
            views, ask, inspections, candidates, checkpoint, progress, catalog
        )
        # Trace masks depend on all three other measurement sets. Prepare in baseline order
        # even when the first selected visual expert is generation_trace.
        prepared = {}
        for role in roles:
            prepare_trace(role)
            prepared[role] = prepare_expert(role)
    else:
        assignments = ((role, None) for role in roles)
    for role, assignment in assignments:
        name = roles[role][0]
        if not main_agent:
            prepare_trace(role)
        saved = checkpoint.restore("agent_" + role) if checkpoint else None
        if saved:
            inspections[role] = saved["checked"]
            candidates.extend(saved["candidates"])
            views.info.update(saved["measurements"])
            views.boxes.update({k: [tuple(b) for b in boxes] for k, boxes in saved["boxes_xyxy"].items()})
            progress("恢复取证 · " + name)
            continue
        start_id = len(candidates)
        prompt, images, regions, seeds = prepared.pop(role) if main_agent else prepare_expert(role)
        if main_agent and assignment is None:
            # Preserve tool candidates and the same verification path, skip specialist discovery.
            inspections[role] = {"status": "tools_only", "reason": "主调查员未安排独立观察"}
            result = []
        else:
            if main_agent:
                prompt += investigator.hint(views, images, assignment, catalog)
            inspections[role], result = collect(
                ask, name, prompt, images, role if paper else None, regions,
                measured_observation if tool_first else observation,
                recover_measured if tool_first else recover_observations,
                on_incomplete=(lambda note: format_notes.update({name: note})) if four else None,
            )
        if four:
            instruments.annotate(seeds, views.info)
            for observation_row in result:
                if instruments.CAPTION.search(observation_row["finding"]):
                    observation_row["program_caption"] = True
        result.extend(seeds)
        for item in result:
            candidates.append({"id": f"E{len(candidates)+1}", "role": role, **item})

        if checkpoint:
            keys = [role]
            if role == "notation":
                keys.append("text_edge_measurement")
            if role == "panels" or (four and role == "encoding"):
                keys.extend(["panels", "whitespace"])
            if four and role == "generation_trace":
                keys = []  # Its raw measurements are already in the preceding snapshot.
            checkpoint.commit("agent_" + role, role=role, checked=inspections[role],
                              candidates=candidates[start_id:], boxes_xyxy=views.boxes,
                              measurements={k: views.info[k] for k in keys if k in views.info})

    if main_agent:
        # Preserve baseline ordering for blind verification, IDs and downstream tie breaks.
        rank = {role: i for i, role in enumerate(roles)}
        candidates.sort(key=lambda row: rank[row["role"]])
        for i, row in enumerate(candidates, 1):
            row["id"] = f"E{i}"
        route = views.info["routing"]
        route["discovery_ids"] = {
            role: [row["id"] for row in candidates if row["role"] == role and not row.get("origin_fact")]
            for role in route["roles"]
        }

    if trace_tools and not four:
        from . import generation_trace
        saved = checkpoint.restore("generation_trace") if checkpoint else None
        if saved:
            progress("恢复生成痕迹测量")
            trace = saved["trace"]
        else:
            progress("生成痕迹测量")
            trace = generation_trace.measure(views.image, views.info, aeroblade=aeroblade)
            if checkpoint:
                checkpoint.commit("generation_trace", trace=trace)
        views.info["generation_trace"] = trace
        inspections["generation_trace"] = {"status": trace["status"], **trace["summary"]}
        for key, box in trace["details"].items():
            views.boxes[key] = [tuple(box)]
        candidates.extend(trace["candidates"])
        trace_ids.update(e["id"] for e in trace["candidates"])

    checked = []
    regular = candidates
    if v8_arm == "8.1":
        verdict, decision_log = v8.original(views, candidates, ask)
        return report(verdict, [])
    if v8_arm in ("8.2", "8.3"):
        saved = checkpoint.restore("v8_assessment") if checkpoint else None
        if saved:
            local_audit = saved["data"]
        else:
            local_audit = v8.assess(views, candidates, ask)
            if checkpoint:
                checkpoint.commit("v8_assessment", data=local_audit)
        if not purify:
            verdict, decision_log = v8.fuse(views.image, candidates, local_audit)
            return report(verdict, [])
    if purify:
        from .purification import purify as purify_evidence, trace_checks
        semantic = [e for e in candidates if e["id"] not in trace_ids]
        checked, purification = purify_evidence(
            views, semantic, ask, review, feedback_rounds, resolver=resolver, checkpoint=checkpoint,
            progress=progress, grounded=grounded,
        )
        if grounded:
            purification["settings"].update(policy=policy, requested_tools=requested)
        regular = [e for e in candidates if e["id"] in trace_ids]
    if v8_arm == "8.3":
        verdict, decision_log = v8.fuse(views.image, candidates, local_audit,
                                        {r["id"]: r for r in checked})
        return report(verdict, checked)
    groups = list(batches(regular))
    if not purify and not groups:
        groups = [[]]
    for n, group in enumerate(groups, 1):
        ids = [e["id"] for e in group]
        # T_AE describes the overview already supplied to the reviewer.
        crops = views.sheet([(e["id"], e["region"]) for e in group if e["id"] != "T_AE"])
        images = [views.overview] + ([crops] if crops is not None else [])
        review_task = REVIEW + (TRACE_REVIEW if set(ids) & (trace_ids - {"T_AE"}) else "")
        if "T_AE" in ids:
            review_task += AE_REVIEW
        review_task += "\n候选证据：" + pack(group) + "\n本图需逐一复核的 ID：" + pack(ids)
        stage = "证据复核" if n == 1 else f"证据复核 第{n}批"
        checked.extend(ask(stage, review_task, images, lambda d, keys=ids: review(d, keys), limit=4096))
    for item in checked:
        if item["id"] in trace_ids and item["direction"] != "neutral":
            format_notes[item["id"]] = f"生成痕迹仅作辅助，已将 {item['direction']} 改为 neutral。"
            item["direction"] = "neutral"
    by_id = {r["id"]: r for r in checked}
    if purify and trace_ids:
        purification["trace_checks"] = trace_checks(views.info["generation_trace"], by_id)
    if resolver:
        from .decision.judge import adjudicate
        verdict, decision_log = adjudicate(views, candidates, by_id, purification, ask, resolver, checkpoint=checkpoint)
        return report(verdict, checked)
    kept = [{"id": e["id"], "region": e["region"], "location": e["location"], "finding": e["finding"],
             "alternative": e["alternative"], "direction": by_id[e["id"]]["direction"],
             "review_reason": by_id[e["id"]]["reason"]} for e in candidates if by_id[e["id"]]["status"] == "keep"]
    eligible = {e["id"]: e["direction"] for e in kept}
    task = VERDICT + (TRACE_VERDICT if trace_ids.intersection(eligible) else "")
    if purify:
        links = [edge for edge in purification["relations"]
                 if edge["left"] in eligible and edge["right"] in eligible]
        task += "\n仅计独立观察，同源测量不重复计票。保留证据的关联：" + pack(links)
        if purification["unresolved_conflicts"]:
            task += "\n存在尚未消解的事实冲突，主裁决须弃判。"
    verdict = ask("来源裁决", task + "\n可引用证据：" + pack(kept), [views.overview],
                  lambda d: decision(d, eligible))
    if purify and purification["unresolved_conflicts"]:
        verdict = {"label": "uncertain", "evidence_ids": [],
                   "explanation": "复查后仍有事实冲突，相关观察未作为来源依据。"}
    return report(verdict, checked)
